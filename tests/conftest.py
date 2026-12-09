"""Fixtures : base de test `svc_test` (créée avec GitRepoSetup : schémas github, embedding, profiles, topics + rôle github_topics),
données SYNTHÉTIQUES (repos SV_*, 20 thèmes) et analyzer simulé. Variable TOPICS_TEST_DB=1 pour activer ces tests."""
import hashlib
import os
import random
import time

import numpy as np
import pytest

os.environ.update(POSTGRES_HOST=os.getenv("TEST_PG_HOST", "127.0.0.1"), POSTGRES_PORT=os.getenv("TEST_PG_PORT", "55432"), POSTGRES_DB="svc_test",
                  POSTGRES_USER="github_topics", POSTGRES_PASSWORD="tp", JOB_POLL_SECONDS="0.3", AUTO_ASSIGN_MINUTES="0", TRAIN_CPUS="2", ASSIGN_CPUS="2")

import psycopg2
from fastapi.testclient import TestClient
from psycopg2.extras import execute_values

from app import auth, db

N, T, D = 1500, 20, 768
ADMIN, VIEWER = {"Authorization": "Bearer admin-token"}, {"Authorization": "Bearer viewer-token"}
THEME_OF: dict[str, int] = {}


def _su():
    return psycopg2.connect(host=os.environ["POSTGRES_HOST"], port=os.environ["POSTGRES_PORT"], dbname="svc_test", user="postgres", password="postgres")


def _seed():
    rnd, rng = random.Random(3), np.random.default_rng(3)
    syl = ["ka", "lo", "mi", "ra", "tel", "ver", "dyn", "sol", "pix", "ner", "qua", "tor", "bex", "lum", "zen", "cor", "fin", "gra", "hy", "jo"]
    word = lambda: "".join(rnd.choice(syl) for _ in range(rnd.randint(2, 3)))
    themes = [list({word() for _ in range(16)}) for _ in range(T)]
    cent = rng.normal(size=(T, D)); cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    c = _su(); cur = c.cursor()
    cur.execute("DELETE FROM topics.model_versions"); cur.execute("DELETE FROM topics.jobs"); cur.execute("DELETE FROM topics.prediction_log")
    cur.execute("DELETE FROM profiles.profiles"); cur.execute("DELETE FROM github.readmes WHERE repository_id LIKE 'SV_%'")
    cur.execute("DELETE FROM github.repositories WHERE id LIKE 'SV_%'")
    rows, ems, rds = [], [], []
    for i in range(N):
        t = i % T; THEME_OF[f"SV_{i}"] = t
        v = cent[t] + rng.normal(size=D) * 0.045; v /= np.linalg.norm(v)
        name = f"{rnd.choice(themes[t])}-{rnd.choice(themes[t])}"
        desc = " ".join(rnd.choice(themes[t]) for _ in range(8))
        tags = [rnd.choice(themes[t]) for _ in range(2)]
        rows.append((f"SV_{i}", name, f"owner{i % 50}/{name}-{i}", desc, tags, int(rng.pareto(1.2) * 100) + 10, "Python", f"owner{i % 50}"))
        ems.append((f"SV_{i}", "[" + ",".join(f"{x:.5f}" for x in v) + "]", hashlib.sha256(f"SV_{i}".encode()).hexdigest()))
        body = " ".join(rnd.choice(themes[t]) if rnd.random() < .8 else "install" for _ in range(120))
        rds.append((f"SV_{i}", "c1", f"# {name}\n\n![b](https://x.io/a.svg)\n\n{body}\n", "2026-01-01"))
    execute_values(cur, "INSERT INTO github.repositories (id,name,full_name,description,topics,stars,language,owner_login,created_at) VALUES %s", rows,
                   template="(%s,%s,%s,%s,%s,%s,%s,%s,now())")
    execute_values(cur, "INSERT INTO github.readmes (repository_id,commit_sha,content,collected_at) VALUES %s", rds)
    execute_values(cur, "INSERT INTO embedding.repo_embeddings (repository_id,embedding,text_hash) VALUES %s", ems, template="(%s,%s::vector,%s)")
    by_theme = {t: [f"SV_{i}" for i in range(N) if i % T == t] for t in range(T)}

    def profile(login, picks, rel_cycle=("owned", "starred", "starred", "watching")):
        cur.execute("INSERT INTO profiles.profiles (login) VALUES (%s)", (login,))
        k = 0
        for t, n in picks:
            for rid in by_theme[t][:n]:
                cur.execute("INSERT INTO profiles.profile_repos (login, repository_id, relation) VALUES (%s,%s,%s)", (login, rid, rel_cycle[k % 4])); k += 1
    profile("alice", [(0, 8), (1, 6)])
    profile("bob", [(5, 12)])
    profile("carol", [(2, 4), (3, 4), (4, 3)])
    cur.execute("INSERT INTO profiles.profiles (login) VALUES ('newbie')")
    cur.execute("INSERT INTO github.repositories (id,name,full_name,stars) VALUES ('SV_X1','x1','newbie/x1',1),('SV_X2','x2','newbie/x2',1)")
    cur.execute("INSERT INTO profiles.profile_repos (login, repository_id, relation) VALUES ('newbie','SV_X1','starred'),('newbie','SV_X2','owned')")
    c.commit(); c.close()
    return by_theme


@pytest.fixture(scope="session")
def seeded():
    if not os.getenv("TOPICS_TEST_DB"):
        pytest.skip("TOPICS_TEST_DB non défini : tests de base ignorés")
    by_theme = _seed()
    yield by_theme
    c = _su(); cur = c.cursor()
    cur.execute("DELETE FROM topics.model_versions"); cur.execute("DELETE FROM topics.jobs")
    cur.execute("DELETE FROM profiles.profiles"); cur.execute("DELETE FROM github.readmes WHERE repository_id LIKE 'SV_%'")
    cur.execute("DELETE FROM github.repositories WHERE id LIKE 'SV_%'")
    c.commit(); c.close()


@pytest.fixture(scope="session")
def analyzer_calls():
    return {"n": 0}


@pytest.fixture(scope="session")
def client(seeded, analyzer_calls):
    users = {"admin-token": {"id": 1, "username": "root", "role": "admin"}, "viewer-token": {"id": 2, "username": "vic", "role": "viewer"}}
    original = auth._fetch_me

    def fake(token):
        analyzer_calls["n"] += 1
        if token == "down-token":
            from fastapi import HTTPException
            raise HTTPException(503, "Service d'authentification injoignable.")
        return users.get(token)
    auth._fetch_me = fake
    from app.main import app
    with TestClient(app) as c:
        yield c
    auth._fetch_me = original


def wait_job(client, job_id, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/jobs/{job_id}").json()
        if j["status"] in ("done", "failed", "cancelled"):
            return j
        time.sleep(1)
    raise TimeoutError(f"job {job_id} : {client.get(f'/jobs/{job_id}').json()}")


SMALL = dict(min_cluster_size=15, min_samples=3, umap_neighbors=15, min_df=1, max_df=1.0, holdout_frac=0.1, auto_evaluate=False)


@pytest.fixture(scope="session")
def model_a(client):
    r = client.post("/models", headers=ADMIN, json={"name": "A", "params": SMALL})
    assert r.status_code == 202, r.text
    job = wait_job(client, r.json()["job"]["id"])
    assert job["status"] == "done", job
    return r.json()["model"]["id"]


@pytest.fixture(scope="session")
def model_b(client, model_a):
    r = client.post("/models", headers=ADMIN, json={"name": "B", "from_model_id": model_a, "params": {"min_cluster_size": 25, "umap_neighbors": 10}})
    assert r.status_code == 202, r.text
    job = wait_job(client, r.json()["job"]["id"])
    assert job["status"] == "done", job
    return r.json()["model"]["id"]

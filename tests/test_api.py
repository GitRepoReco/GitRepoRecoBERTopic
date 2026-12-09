"""API : accès, validation, droits de la base. Ne demande aucun entraînement."""
import psycopg2
import pytest

from conftest import ADMIN, VIEWER


def test_health_and_public_reads(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["database"] == "ok" and r.json()["job_manager"] == "active"
    assert client.get("/models").status_code == 200                       # PUBLIC_READ
    p = client.get("/params").json()
    assert p["train"]["min_cluster_size"]["default"] == 30 and p["recommend"]["k_max"] == 50


def test_actions_need_admin(client):
    body = {"name": "x", "params": {}}
    assert client.post("/models", json=body).status_code == 401
    assert client.post("/models", json=body, headers={"Authorization": "Bearer nope"}).status_code == 401
    assert client.post("/models", json=body, headers=VIEWER).status_code == 403
    assert client.post("/jobs/1/cancel", headers=VIEWER).status_code == 403
    assert client.patch("/models/1/topics", json={"updates": [{"topic_id": 0, "hidden": True}]}, headers=VIEWER).status_code == 403
    assert client.delete("/models/1", headers=VIEWER).status_code == 403
    assert client.post("/models/1/activate", headers=VIEWER).status_code == 403


def test_analyzer_down_gives_503_not_401(client):
    r = client.post("/models", json={"name": "x"}, headers={"Authorization": "Bearer down-token"})
    assert r.status_code == 503


def test_analyzer_called_once_per_token_within_cache(client, analyzer_calls):
    before = analyzer_calls["n"]
    for _ in range(5):
        client.get("/models", headers=VIEWER)
    assert analyzer_calls["n"] - before <= 1


def test_invalid_training_params_rejected(client):
    for bad in ({"min_cluster_size": 1}, {"unknown": 3}, {"temperature": 5}, {"cluster_selection": "xx"}, {"sample_size": -1}):
        r = client.post("/models", json={"name": "bad", "params": bad}, headers=ADMIN)
        assert r.status_code == 422, (bad, r.text)
    assert client.post("/models", json={"name": "", "params": {}}, headers=ADMIN).status_code == 422
    assert client.post("/models", json={"name": "x", "from_model_id": 999999}, headers=ADMIN).status_code == 404
    assert client.get("/models").json() == [] or all(m["name"] != "bad" for m in client.get("/models").json())


def test_unknown_resources(client):
    assert client.get("/models/999999").status_code == 404
    assert client.get("/jobs/999999").status_code == 404
    assert client.post("/jobs/999999/cancel", headers=ADMIN).status_code == 404
    assert client.get("/recommendations/Bad Login").status_code == 422
    assert client.get("/recommendations/alice").status_code == 404        # aucune version active pour l'instant... (voir test_pipeline pour la suite)


def test_topics_role_is_least_privilege(seeded):
    import os
    c = psycopg2.connect(host=os.environ["POSTGRES_HOST"], port=os.environ["POSTGRES_PORT"], dbname="svc_test", user="github_topics", password="tp")
    cur = c.cursor()
    cur.execute("SELECT count(*) FROM github.repositories"); cur.execute("SELECT count(*) FROM profiles.profiles")
    for sql in ("UPDATE github.repositories SET stars = 0", "DELETE FROM embedding.repo_embeddings", "INSERT INTO profiles.profiles (login) VALUES ('zz')",
                "SELECT * FROM analyzer.users", "CREATE TABLE topics.x (a int)"):
        with pytest.raises(psycopg2.errors.InsufficientPrivilege):
            cur.execute(sql)
        c.rollback()
    c.close()

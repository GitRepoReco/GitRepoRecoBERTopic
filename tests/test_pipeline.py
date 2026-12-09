"""Chaîne complète sur données synthétiques : entraînement (processus séparé) -> rattachement -> activation -> recommandations -> évaluation."""
import numpy as np
import psycopg2

from conftest import ADMIN, VIEWER, THEME_OF, wait_job, _su


def _q(sql, args=()):
    c = _su(); cur = c.cursor(); cur.execute(sql, args)
    rows = cur.fetchall() if cur.description else None
    c.commit(); c.close()
    return rows


def test_training_produces_a_usable_model(client, model_a):
    m = client.get(f"/models/{model_a}").json()
    assert m["status"] == "candidate" and m["algorithm"] == "bertopic" and m["finished_at"]
    assert 10 <= m["n_topics"] <= 40, m["n_topics"]                       # 20 thèmes synthétiques
    assert m["embedding_model"] == "intfloat/multilingual-e5-base"
    met = m["metrics"]
    for key in ("outlier_rate", "word_diversity", "npmi_mean", "peak_rss_mb", "timing", "top_prob_median", "entropy_median", "holdout",
                "cos_nearest_centroid_median", "size_median", "n_fit"):
        assert key in met, key
    assert met["peak_rss_mb"] > 50 and met["timing"]["fit_s"] > 0 and met["holdout"]["agreement_bertopic_vs_distribution"] is not None
    assert 0 <= met["outlier_rate"] <= 1 and met["npmi_mean"] is not None
    assert m["params"]["min_cluster_size"] == 15                           # copie exacte des hyperparamètres
    jobs = client.get(f"/jobs?model_id={model_a}&kind=train").json()
    assert jobs[0]["status"] == "done" and jobs[0]["progress"] == 1
    ev = client.get(f"/jobs/{jobs[0]['id']}").json()["events"]
    assert any("topics" in e["message"] for e in ev)


def test_centroids_are_unit_vectors_and_topics_have_words(client, model_a):
    rows = _q("SELECT size, array_length(words,1), centroid::text FROM topics.topics WHERE model_id = %s", (model_a,))
    assert rows and all(r[1] and r[1] >= 3 for r in rows)
    norms = [np.linalg.norm(np.array(eval(r[2]))) for r in rows]
    assert np.allclose(norms, 1.0, atol=1e-3)


def test_every_embedded_repo_is_assigned_with_a_valid_distribution(client, model_a, seeded):
    n_emb = _q("SELECT count(*) FROM embedding.repo_embeddings")[0][0]
    assert _q("SELECT count(*) FROM topics.repo_assignments WHERE model_id = %s", (model_a,))[0][0] == n_emb
    mx = _q("SELECT max(c), min(c) FROM (SELECT count(*) c FROM topics.repo_topics WHERE model_id = %s GROUP BY repository_id) t", (model_a,))[0]
    assert mx[0] <= 20 and mx[1] >= 1
    assert _q("SELECT count(*) FROM (SELECT sum(prob) s FROM topics.repo_topics WHERE model_id = %s GROUP BY repository_id) t WHERE s > 1.0001", (model_a,))[0][0] == 0
    # un topic = un thème : pureté élevée
    rows = _q("SELECT repository_id, top_topic FROM topics.repo_assignments WHERE model_id = %s AND repository_id LIKE 'SV\\_%%'", (model_a,))
    by_topic = {}
    for rid, t in rows:
        if rid in THEME_OF:
            by_topic.setdefault(t, []).append(THEME_OF[rid])
    purity = sum(max(np.bincount(v)) for v in by_topic.values()) / sum(len(v) for v in by_topic.values())
    assert purity > 0.9, purity


def test_assignment_is_incremental(client, model_a, seeded):
    _q("INSERT INTO github.repositories (id,name,full_name,stars,topics) VALUES ('SV_NEW','n','new/n',5,'{}')")
    emb = _q("SELECT embedding::text FROM embedding.repo_embeddings WHERE repository_id = 'SV_0'")[0][0]
    _q("INSERT INTO embedding.repo_embeddings (repository_id, embedding, text_hash) VALUES ('SV_NEW', %s::vector, %s)", (emb, "0" * 64))
    r = client.post(f"/models/{model_a}/assign", headers=ADMIN, json={"mode": "missing"})
    assert r.status_code == 202
    j = wait_job(client, r.json()["id"])
    assert j["status"] == "done" and "1 repos" in j["message"]
    a = _q("SELECT top_topic FROM topics.repo_assignments WHERE model_id = %s AND repository_id IN ('SV_NEW','SV_0')", (model_a,))
    assert len({x[0] for x in a}) == 1                                    # même vecteur -> même topic
    _q("DELETE FROM github.repositories WHERE id = 'SV_NEW'")


def test_recommendations_need_an_active_model_then_work(client, model_a, seeded):
    assert client.get("/recommendations/alice").status_code == 404
    assert client.post(f"/models/{model_a}/activate", headers=VIEWER).status_code == 403
    r = client.post(f"/models/{model_a}/activate", headers=ADMIN)
    assert r.status_code == 200 and r.json()["status"] == "active" and r.json()["activated_by"] == "root"

    rec = client.get("/recommendations/alice?k=12").json()
    assert rec["model"]["id"] == model_a and rec["profile"]["n_used"] == 14 and rec["latency_ms"] > 0
    assert len(rec["items"]) == 12 and len({i["id"] for i in rec["items"]}) == 12
    own = set(seeded[0][:8]) | set(seeded[1][:6])
    assert not {i["id"] for i in rec["items"]} & own                       # jamais un repo déjà connu du profil
    themes = [THEME_OF[i["id"]] for i in rec["items"] if i["id"] in THEME_OF]
    assert sum(t in (0, 1) for t in themes) / len(themes) >= 0.9, themes
    assert {0, 1} <= set(themes)                                           # les DEUX centres d'intérêt sont couverts
    assert len(rec["interests"]) >= 2 and abs(sum(i["weight"] for i in rec["interests"]) - 1) < 0.05
    first = rec["items"][0]
    assert first["similar_to"]["full_name"] and first["interest"]["topic_id"] is not None and 0 < first["score"] <= 1
    assert {"full_name", "stars", "language", "owner_login", "topics", "url", "total_watchers", "total_releases", "languages", "last_commit_date"} <= set(first)

    bob = client.get("/recommendations/bob").json()
    assert all(THEME_OF[i["id"]] == 5 for i in bob["items"] if i["id"] in THEME_OF)
    assert client.get("/recommendations/ghost").status_code == 404
    nb = client.get("/recommendations/newbie")
    assert nb.status_code == 409 and nb.json()["detail"]["n_embedded"] == 0
    assert client.get("/recommendations/alice?k=999").status_code == 422


def test_adhoc_recommendations(client, model_a, seeded):
    names = [r[0] for r in _q("SELECT full_name FROM github.repositories WHERE id = ANY(%s)", (seeded[7][:6],))]
    r = client.post("/recommendations", json={"repositories": names, "k": 10})
    assert r.status_code == 200 and len(r.json()["items"]) == 10
    assert all(THEME_OF[i["id"]] == 7 for i in r.json()["items"] if i["id"] in THEME_OF)
    assert client.post("/recommendations", json={"repositories": ["nobody/nothing"]}).status_code == 409


def test_hidden_topics_are_never_proposed(client, model_a):
    rec = client.get("/recommendations/alice").json()
    top = rec["interests"][0]["topic_id"]
    t = client.get(f"/models/{model_a}/topics/{top}").json()
    assert t["sample_repos"] and t["n_assigned_repos"] > 0
    assert client.patch(f"/models/{model_a}/topics", json={"updates": [{"topic_id": top, "hidden": True, "label": "spam"}]}, headers=ADMIN).json() == {"updated": 1}
    after = client.get("/recommendations/alice").json()
    assert top not in [i["topic_id"] for i in after["interests"]]
    assert top not in {i["interest"]["topic_id"] for i in after["items"]}
    assert len(after["items"]) == 15
    hidden = client.get(f"/models/{model_a}/topics?hidden=true").json()
    assert hidden["total"] == 1 and hidden["items"][0]["label"] == "spam"
    client.patch(f"/models/{model_a}/topics", json={"updates": [{"topic_id": top, "hidden": False, "label": ""}]}, headers=ADMIN)
    assert client.get(f"/models/{model_a}/topics?hidden=true").json()["total"] == 0
    assert top in [i["topic_id"] for i in client.get("/recommendations/alice").json()["interests"]]


def test_topic_list_search_and_paging(client, model_a):
    allt = client.get(f"/models/{model_a}/topics?limit=5").json()
    assert allt["total"] >= 10 and len(allt["items"]) == 5 and allt["items"][0]["size"] >= allt["items"][1]["size"]
    word = allt["items"][0]["words"][0]
    found = client.get(f"/models/{model_a}/topics?q={word}").json()
    assert found["total"] >= 1 and any(word in " ".join(i["words"]) for i in found["items"])
    assert client.get(f"/models/{model_a}/topics/99999").status_code == 404


def test_knn_baseline_version(client, model_a, seeded):
    r = client.post("/models", headers=ADMIN, json={"name": "kNN", "algorithm": "knn_embedding"})
    assert r.status_code == 202 and r.json()["job"] is None and r.json()["model"]["status"] == "candidate"
    kid = r.json()["model"]["id"]
    rec = client.get(f"/recommendations/bob?model_id={kid}&k=10").json()
    assert rec["model"]["algorithm"] == "knn_embedding" and len(rec["items"]) == 10
    assert all(THEME_OF[i["id"]] == 5 for i in rec["items"] if i["id"] in THEME_OF)
    assert client.get(f"/models/{model_a}").json()["status"] == "active"   # la baseline n'a rien changé au service
    assert client.post(f"/models/{kid}/assign", headers=ADMIN).status_code == 409


def test_offline_evaluation_compares_with_baselines(client, model_a):
    r = client.post(f"/models/{model_a}/evaluate", headers=ADMIN, json={"min_repos": 8})
    assert r.status_code == 202
    j = wait_job(client, r.json()["id"])
    assert j["status"] == "done", j
    ev = client.get(f"/models/{model_a}/evaluations").json()[0]["metrics"]
    assert ev["n_profiles"] == 3 and "caveat" in ev
    m, knn, pop = (ev["methods"][k] for k in ("model", "knn_baseline", "popularity_baseline"))
    for meth in (m, knn, pop):
        for k in ("@5", "@10", "@20"):
            assert all(0 <= v <= 1 for v in meth[k].values() if v is not None)
    assert m["@20"]["hit"] > pop["@20"]["hit"] and m["@20"]["recall"] > pop["@20"]["recall"]
    assert m["intra_list_diversity"] is not None and ev["model_topics_per_list"] >= 1
    assert client.get(f"/models/{model_a}").json()["latest_evaluation"]["id"]


def test_versioning_compare_activate_delete(client, model_a, model_b):
    assert client.get(f"/models/{model_b}").json()["params"]["min_cluster_size"] == 25
    assert client.get(f"/models/{model_b}").json()["params"]["min_df"] == 1           # hérité de from_model_id
    cmp = client.get(f"/models/{model_a}/compare/{model_b}").json()
    assert cmp["n_common_repos"] > 1400 and 0.5 < cmp["nmi"] <= 1 and 0.5 < cmp["agreement_a_in_b"] <= 1
    assert client.delete(f"/models/{model_a}", headers=ADMIN).status_code == 409        # active : protégée
    assert client.post(f"/models/{model_b}/activate", headers=ADMIN).status_code == 200
    states = {m["id"]: m["status"] for m in client.get("/models").json()}
    assert states[model_b] == "active" and states[model_a] == "archived"
    assert sum(s == "active" for s in states.values()) == 1
    assert client.get("/recommendations/alice").json()["model"]["id"] == model_b
    assert client.post(f"/models/{model_a}/activate", headers=ADMIN).status_code == 200  # retour arrière possible
    assert client.delete(f"/models/{model_b}", headers=ADMIN).status_code == 204
    assert _q("SELECT count(*) FROM topics.topics WHERE model_id = %s", (model_b,))[0][0] == 0   # cascade
    assert _q("SELECT count(*) FROM topics.repo_topics WHERE model_id = %s", (model_b,))[0][0] == 0


def test_serving_metrics_and_overview(client, model_a):
    s = client.get("/metrics/serving?days=1").json()
    assert s["per_model"] and s["per_model"][0]["calls"] >= 3 and s["per_model"][0]["p95_ms"] is not None and s["per_day"]
    o = client.get("/metrics/overview").json()
    assert o["n_embeddings"] >= 1500 and o["n_profiles"] == 4 and o["active_model"]["id"] == model_a and o["active_model"]["n_unassigned_repos"] == 0

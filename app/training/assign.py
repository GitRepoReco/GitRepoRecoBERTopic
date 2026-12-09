"""Rattachement des repos à un modèle : distribution = softmax(cos / T) sur les centroïdes, on garde les TOP_K_TOPICS plus gros topics.

Aucune dépendance à BERTopic ici : un produit matriciel et un softmax. C'est aussi ce que fait la prédiction.
"""
import json

import numpy as np
from psycopg2.extras import execute_values

from .. import config
from . import metrics


def load_centroids(conn, model_id: int) -> tuple[np.ndarray, float]:
    """(centroïdes K x 768 normalisés, température) d'un modèle BERTopic."""
    with conn.cursor() as cur:
        cur.execute("SELECT params FROM topics.model_versions WHERE id = %s", (model_id,))
        row = cur.fetchone()
        if row is None:
            raise LookupError(f"modèle {model_id} introuvable")
        temperature = float(row[0].get("temperature", 0.005))
        cur.execute("SELECT topic_id, centroid::text FROM topics.topics WHERE model_id = %s ORDER BY topic_id", (model_id,))
        rows = cur.fetchall()
    conn.commit()
    if not rows:
        raise LookupError(f"modèle {model_id} sans topics")
    ids = [r[0] for r in rows]
    if ids != list(range(len(ids))):
        raise RuntimeError("numérotation des topics inattendue")
    C = np.asarray([json.loads(r[1]) for r in rows], dtype=np.float32)
    return metrics.unit(C), temperature


def count_missing(conn, model_id: int) -> int:
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM embedding.repo_embeddings e WHERE NOT EXISTS "
                    "(SELECT 1 FROM topics.repo_assignments a WHERE a.model_id = %s AND a.repository_id = e.repository_id)", (model_id,))
        n = cur.fetchone()[0]
    conn.commit()
    return n


def assign(conn, model_id: int, mode: str = "missing", job=None, p0: float = 0.0, p1: float = 1.0) -> dict:
    """mode='missing' : seulement les repos sans rattachement pour ce modèle ; mode='all' : on repart de zéro."""
    C, T = load_centroids(conn, model_id)
    if mode == "all":
        with conn.cursor() as cur:
            cur.execute("DELETE FROM topics.repo_assignments WHERE model_id = %s", (model_id,))
        conn.commit()
    total = count_missing(conn, model_id)
    if job:
        job.event(f"Rattachement : {total:,} repos à classer (mode {mode})")
    done, last = 0, ""
    k_keep = min(config.TOP_K_TOPICS, C.shape[0])
    while True:
        with conn.cursor() as cur:
            cur.execute("SELECT e.repository_id, e.embedding::real[] FROM embedding.repo_embeddings e "
                        "WHERE e.repository_id > %s AND NOT EXISTS (SELECT 1 FROM topics.repo_assignments a "
                        "WHERE a.model_id = %s AND a.repository_id = e.repository_id) "
                        "ORDER BY e.repository_id LIMIT %s", (last, model_id, config.ASSIGN_BATCH))
            rows = cur.fetchall()
        conn.commit()
        if not rows:
            break
        last = rows[-1][0]
        X = np.asarray([r[1] for r in rows], dtype=np.float32)
        cos = metrics.unit(X) @ C.T
        D = metrics.to_dist(X, C, T)
        top = np.argpartition(-D, k_keep - 1, axis=1)[:, :k_keep] if C.shape[0] > k_keep else np.tile(np.arange(C.shape[0]), (len(rows), 1))
        top_p = np.take_along_axis(D, top, 1)
        order = np.argsort(-top_p, axis=1)
        top, top_p = np.take_along_axis(top, order, 1), np.take_along_axis(top_p, order, 1)
        ent, best_cos = metrics.entropy(D), cos.max(1)
        assignments = [(model_id, rid, int(top[i, 0]), float(top_p[i, 0]), float(ent[i]), float(best_cos[i])) for i, (rid, _) in enumerate(rows)]
        links = [(model_id, rows[i][0], int(top[i, j]), float(min(1.0, top_p[i, j])))
                 for i in range(len(rows)) for j in range(top.shape[1]) if j == 0 or top_p[i, j] >= config.MIN_STORE_PROB]
        with conn.cursor() as cur:
            execute_values(cur, "INSERT INTO topics.repo_assignments (model_id, repository_id, top_topic, top_prob, entropy, max_cosine) VALUES %s "
                                "ON CONFLICT DO NOTHING", assignments, page_size=2000)
            execute_values(cur, "INSERT INTO topics.repo_topics (model_id, repository_id, topic_id, prob) VALUES %s ON CONFLICT DO NOTHING",
                           links, page_size=10000)
        conn.commit()
        done += len(rows)
        if job:
            job.progress(p0 + (p1 - p0) * min(1.0, done / max(total, 1)), "rattachement", f"{done:,} / {total:,} repos rattachés")
    return {"assigned": done, "mode": mode}

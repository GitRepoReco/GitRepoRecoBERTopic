"""Modèle chargé pour servir des prédictions : centroïdes (K x 768 = ~2 Mo pour 714 topics), température, mots, topics masqués.

Pas de BERTopic, d'UMAP ni de HDBSCAN ici : seulement numpy. Le cache garde au plus 2 modèles ; les réglages éditables (topics
masqués, labels) sont relus au plus toutes les 60 s, ou tout de suite quand l'API les modifie.
"""
import threading
import time

import numpy as np

from ..training import assign

_TTL = 60.0
_cache: dict[int, "Runtime"] = {}
_lock = threading.Lock()


class Runtime:
    def __init__(self, model_id, name, algorithm, params, C, T, words, labels, hidden):
        self.model_id, self.name, self.algorithm, self.params = model_id, name, algorithm, params
        self.C, self.T = C, T
        self.words, self.labels, self.hidden = words, labels, hidden
        self.loaded_at = time.monotonic()

    def topic_label(self, t: int) -> str:
        return self.labels[t] or ", ".join(self.words[t][:4])


def _load(conn, model_id: int) -> Runtime:
    with conn.cursor() as cur:
        cur.execute("SELECT name, algorithm, params, status FROM topics.model_versions WHERE id = %s", (model_id,))
        row = cur.fetchone()
    conn.commit()
    if row is None:
        raise LookupError(f"modèle {model_id} introuvable")
    name, algorithm, params, status = row
    if algorithm == "knn_embedding":
        return Runtime(model_id, name, algorithm, params, None, None, [], [], np.zeros(0, bool))
    if status in ("training", "failed"):
        raise ValueError(f"modèle {model_id} non utilisable (statut {status})")
    C, T = assign.load_centroids(conn, model_id)
    with conn.cursor() as cur:
        cur.execute("SELECT topic_id, words, label, hidden FROM topics.topics WHERE model_id = %s ORDER BY topic_id", (model_id,))
        rows = cur.fetchall()
    conn.commit()
    return Runtime(model_id, name, algorithm, params, C, T, [r[1] for r in rows], [r[2] for r in rows], np.array([r[3] for r in rows], bool))


def _refresh_editable(conn, rt: Runtime) -> None:
    with conn.cursor() as cur:
        cur.execute("SELECT label, hidden FROM topics.topics WHERE model_id = %s ORDER BY topic_id", (rt.model_id,))
        rows = cur.fetchall()
    conn.commit()
    rt.labels, rt.hidden = [r[0] for r in rows], np.array([r[1] for r in rows], bool)
    rt.loaded_at = time.monotonic()


def get_runtime(conn, model_id: int) -> Runtime:
    with _lock:
        rt = _cache.get(model_id)
    if rt is not None:
        if rt.algorithm == "bertopic" and time.monotonic() - rt.loaded_at > _TTL:
            _refresh_editable(conn, rt)
        return rt
    rt = _load(conn, model_id)
    with _lock:
        _cache[model_id] = rt
        while len(_cache) > 2:
            _cache.pop(min(_cache, key=lambda k: _cache[k].loaded_at))
    return rt


def invalidate(model_id: int | None = None) -> None:
    with _lock:
        if model_id is None:
            _cache.clear()
        else:
            _cache.pop(model_id, None)


def active_model_id(conn) -> int | None:
    with conn.cursor() as cur:
        cur.execute("SELECT id FROM topics.model_versions WHERE status = 'active'")
        row = cur.fetchone()
    conn.commit()
    return row[0] if row else None

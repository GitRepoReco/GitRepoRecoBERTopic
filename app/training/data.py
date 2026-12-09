"""Extraction du corpus d'entraînement : repos + embeddings (768) + texte nettoyé, par lots, sans jamais garder les README bruts."""
from dataclasses import dataclass, field

import numpy as np

from .textprep import build_doc

DIM = 768
BATCH = 1000

FETCH = """
    SELECT e.repository_id, r.full_name, r.name, r.description, r.topics, r.stars, e.embedding::real[],
           (SELECT left(m.content, 4000) FROM github.readmes m WHERE m.repository_id = r.id ORDER BY m.collected_at DESC, m.id DESC LIMIT 1)
    FROM embedding.repo_embeddings e JOIN github.repositories r ON r.id = e.repository_id
    WHERE e.repository_id = ANY(%s)"""


@dataclass
class Corpus:
    ids: list = field(default_factory=list)
    docs: list = field(default_factory=list)
    stars: list = field(default_factory=list)
    tags: list = field(default_factory=list)
    X: np.ndarray | None = None          # (n, 768) float32
    n_dropped_short: int = 0


def fingerprint(conn) -> dict:
    with conn.cursor() as cur:
        cur.execute("SELECT count(*), max(embedded_at) FROM embedding.repo_embeddings")
        n, last = cur.fetchone()
        cur.execute("SELECT model_name, count(*) FROM embedding.repo_embeddings GROUP BY 1 ORDER BY 2 DESC")
        models = cur.fetchall()
    conn.commit()
    return {"n_embeddings": n, "last_embedded_at": last.isoformat() if last else None, "embedding_models": {m: c for m, c in models}}


def pick_ids(conn, sample_size: int, seed: int) -> list[str]:
    """Identifiants des repos à utiliser : tous, ou un tirage reproductible (tri sur un hachage, indépendant de l'ordre d'insertion)."""
    with conn.cursor() as cur:
        if sample_size and sample_size > 0:
            cur.execute("SELECT repository_id FROM embedding.repo_embeddings ORDER BY md5(repository_id || %s::text) LIMIT %s", (seed, int(sample_size * 1.1) + 10))
        else:
            cur.execute("SELECT repository_id FROM embedding.repo_embeddings ORDER BY repository_id")
        ids = [r[0] for r in cur.fetchall()]
    conn.commit()
    return ids


def load_corpus(conn, sample_size: int, seed: int, readme_chars: int, min_text_chars: int, on_progress=None) -> Corpus:
    ids = pick_ids(conn, sample_size, seed)
    corpus = Corpus()
    chunks = []
    for start in range(0, len(ids), BATCH):
        batch = ids[start:start + BATCH]
        with conn.cursor() as cur:
            cur.execute(FETCH, (batch,))
            rows = cur.fetchall()
        conn.commit()
        vecs = []
        for rid, full_name, name, desc, tags, stars, emb, readme in rows:
            doc = build_doc(name, desc, tags, readme, readme_chars)
            if len(doc) < min_text_chars:
                corpus.n_dropped_short += 1
                continue
            corpus.ids.append(rid); corpus.docs.append(doc); corpus.stars.append(stars or 0); corpus.tags.append(list(tags or []))
            vecs.append(emb)
        if vecs:
            chunks.append(np.asarray(vecs, dtype=np.float32))
        if on_progress:
            on_progress(min(1.0, (start + len(batch)) / max(len(ids), 1)))
    corpus.X = np.vstack(chunks) if chunks else np.zeros((0, DIM), np.float32)
    if sample_size and len(corpus.ids) > sample_size:                          # on avait pris 10 % de marge pour compenser les textes trop courts
        n = sample_size
        corpus.ids, corpus.docs, corpus.stars, corpus.tags = corpus.ids[:n], corpus.docs[:n], corpus.stars[:n], corpus.tags[:n]
        corpus.X = corpus.X[:n]
    return corpus

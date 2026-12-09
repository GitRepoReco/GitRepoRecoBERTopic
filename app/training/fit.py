"""Entraînement BERTopic sur embeddings précalculés (embedding_model=None : UMAP -> HDBSCAN -> c-TF-IDF), puis centroïdes.

Tourne TOUJOURS dans un processus à part (app.worker) : à sa sortie, la mémoire et les cœurs sont rendus au système.
"""
import json
import resource
import time

import numpy as np

from . import data, metrics
from .textprep import STOP, TOKEN_PATTERN
from ..params import TrainParams


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0      # Linux : ko


def _fit_bertopic(docs, X, p: TrainParams):
    from bertopic import BERTopic
    from bertopic.vectorizers import ClassTfidfTransformer
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    umap_model = UMAP(n_neighbors=p.umap_neighbors, n_components=p.umap_dims, min_dist=0.0, metric="cosine", random_state=p.seed)
    hdbscan_model = HDBSCAN(min_cluster_size=p.min_cluster_size, min_samples=p.min_samples, metric="euclidean",
                            cluster_selection_method=p.cluster_selection, prediction_data=p.evaluate_holdout)
    vectorizer = CountVectorizer(stop_words=STOP, ngram_range=(1, p.ngram_max), min_df=p.min_df, max_df=p.max_df,
                                 max_features=p.max_features, token_pattern=TOKEN_PATTERN)
    ctfidf = ClassTfidfTransformer(reduce_frequent_words=True, bm25_weighting=True)
    model = BERTopic(embedding_model=None, umap_model=umap_model, hdbscan_model=hdbscan_model, vectorizer_model=vectorizer,
                     ctfidf_model=ctfidf, calculate_probabilities=False, top_n_words=p.top_words, verbose=False)
    topics, _ = model.fit_transform(docs, embeddings=X)
    return model, np.asarray(topics)


def train(conn, job, model_id: int, p: TrainParams) -> dict:
    """Entraîne, enregistre topics + centroïdes + métriques dans la base. Retourne les métriques."""
    t = {}
    t0 = time.time()

    job.progress(0.01, "extraction", "Lecture des repos, embeddings et README")
    fp = data.fingerprint(conn)
    corpus = data.load_corpus(conn, p.sample_size, p.seed, p.readme_chars, p.min_text_chars,
                              on_progress=lambda f: job.progress(0.01 + 0.19 * f))
    t["extraction_s"] = round(time.time() - t0, 1)
    n = len(corpus.ids)
    job.event(f"{n:,} repos extraits ({corpus.n_dropped_short:,} écartés : texte trop court) en {t['extraction_s']:.0f} s, pic mémoire {peak_rss_mb():.0f} Mo")
    if n < 500:
        raise RuntimeError(f"Corpus trop petit pour BERTopic ({n} repos).")
    if corpus.X.shape[1] != data.DIM:
        raise RuntimeError(f"Dimension d'embedding inattendue : {corpus.X.shape[1]} (attendu {data.DIM}).")

    rng = np.random.default_rng(p.seed)
    is_hold = np.zeros(n, bool)
    n_hold = int(n * p.holdout_frac)
    if n_hold:
        is_hold[rng.choice(n, n_hold, replace=False)] = True
    fit_idx, hold_idx = np.where(~is_hold)[0], np.where(is_hold)[0]
    X_fit, X_hold = corpus.X[fit_idx], corpus.X[hold_idx]
    docs_fit = [corpus.docs[i] for i in fit_idx]
    docs_hold = [corpus.docs[i] for i in hold_idx]
    tags_fit = [corpus.tags[i] for i in fit_idx]

    job.progress(0.22, "fit", f"BERTopic sur {len(fit_idx):,} repos (UMAP, HDBSCAN, c-TF-IDF)")
    t1 = time.time()
    with job.heartbeat("Fit BERTopic"):
        model, topics = _fit_bertopic(docs_fit, X_fit, p)
    t["fit_s"] = round(time.time() - t1, 1)
    info = model.get_topic_info()
    real = info[info.Topic >= 0].sort_values("Topic")
    topic_ids = real.Topic.to_numpy()
    if len(topic_ids) == 0:
        raise RuntimeError("Aucun topic trouvé : baisser min_cluster_size ou min_samples.")
    if not (topic_ids == np.arange(len(topic_ids))).all():
        raise RuntimeError("Numérotation des topics inattendue.")
    words = [[w for w, _ in model.get_topic(int(k))[:p.top_words]] for k in topic_ids]
    sizes = np.array([(topics == k).sum() for k in topic_ids])
    job.event(f"{len(topic_ids)} topics, {(topics == -1).mean():.1%} d'outliers, fit en {t['fit_s'] / 60:.1f} min, pic mémoire {peak_rss_mb():.0f} Mo")

    job.progress(0.78, "centroides", "Centroïdes et métriques")
    cent = metrics.unit(np.vstack([X_fit[topics == k].mean(0) for k in topic_ids])).astype(np.float32)

    m = {"n_fit": int(len(fit_idx)), "n_holdout": int(len(hold_idx)), "n_dropped_short": int(corpus.n_dropped_short),
         "outlier_rate": float((topics == -1).mean())}
    m.update(metrics.size_and_diversity(words, sizes, len(fit_idx)))
    m.update(metrics.npmi_coherence(docs_fit, words))
    m.update(metrics.external_tag_agreement(tags_fit, topics))
    m.update(metrics.distribution_quality(X_fit, topics, cent, p.temperature))

    if p.evaluate_holdout and len(hold_idx):
        job.progress(0.82, "holdout", "Validation sur des repos jamais vus (transform)")
        t2 = time.time()
        with job.heartbeat("Validation hold-out"):
            topics_h, _ = model.transform(docs_hold, embeddings=X_hold)
        topics_h = np.asarray(topics_h)
        Dh = metrics.to_dist(X_hold, cent, p.temperature)
        mm = topics_h >= 0
        m["holdout"] = {
            "outlier_rate": float((topics_h == -1).mean()),
            "agreement_bertopic_vs_distribution": float((topics_h[mm] == Dh.argmax(1)[mm]).mean()) if mm.any() else None,
            "top_prob_median": float(np.median(Dh.max(1))),
            "entropy_median": float(np.median(metrics.entropy(Dh))),
            "transform_s": round(time.time() - t2, 1),
        }
    t["total_s"] = round(time.time() - t0, 1)
    m["timing"] = t
    m["peak_rss_mb"] = round(peak_rss_mb())

    job.progress(0.9, "enregistrement", "Écriture du modèle dans la base")
    _save(conn, model_id, words, sizes, cent, m, fp, n_fit=len(fit_idx))
    return m


def _save(conn, model_id, words, sizes, cent, m, fp, n_fit) -> None:
    from psycopg2.extras import execute_values
    rows = [(model_id, int(k), int(sizes[k]), words[k], "[" + ",".join(f"{x:.7g}" for x in cent[k]) + "]") for k in range(len(words))]
    with conn.cursor() as cur:
        cur.execute("DELETE FROM topics.topics WHERE model_id = %s", (model_id,))
        execute_values(cur, "INSERT INTO topics.topics (model_id, topic_id, size, words, centroid) VALUES %s", rows,
                       template="(%s,%s,%s,%s,%s::vector)")
        models = fp.get("embedding_models") or {}
        embedding_model = max(models, key=models.get) if models else None
        cur.execute("UPDATE topics.model_versions SET n_topics = %s, n_fit_repos = %s, embedding_model = %s, data_fingerprint = %s::jsonb, "
                    "metrics = %s::jsonb WHERE id = %s",
                    (len(words), n_fit, embedding_model, json.dumps(fp), json.dumps(m), model_id))
    conn.commit()

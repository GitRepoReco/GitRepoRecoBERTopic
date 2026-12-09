"""Métriques intrinsèques d'un modèle de topics (aucune vérité terrain n'existe : on en combine plusieurs, chacune partielle)."""
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import completeness_score, homogeneity_score, v_measure_score

from .textprep import STOP, TOKEN_PATTERN


def unit(a: np.ndarray) -> np.ndarray:
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def to_dist(X: np.ndarray, centroids: np.ndarray, temperature: float) -> np.ndarray:
    """softmax(cos(e, centroïde_k) / T). Même calcul pour un repo du fit, du hold-out ou d'un profil : c'est ce qui les rend comparables."""
    z = (unit(np.asarray(X, dtype=np.float32)) @ centroids.T) / temperature
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def entropy(D: np.ndarray) -> np.ndarray:
    return -(D * np.log(D + 1e-12)).sum(1)


def size_and_diversity(topic_words: list[list[str]], sizes: np.ndarray, n_fit: int) -> dict:
    all_words = [w for ws in topic_words for w in ws]
    return {
        "n_topics": int(len(topic_words)),
        "size_min": int(sizes.min()) if len(sizes) else 0,
        "size_median": float(np.median(sizes)) if len(sizes) else 0.0,
        "size_max": int(sizes.max()) if len(sizes) else 0,
        "size_max_share": float(sizes.max() / max(n_fit, 1)) if len(sizes) else 0.0,
        "word_diversity": float(len(set(all_words)) / max(len(all_words), 1)),      # 1 = aucun mot répété d'un topic à l'autre
    }


def npmi_coherence(docs: list[str], topic_words: list[list[str]], max_docs: int = 30_000, seed: int = 0) -> dict:
    """Cohérence NPMI (moyenne sur les paires de mots de chaque topic, présence dans un document) : -1 à 1, plus haut = mots qui vont ensemble."""
    rng = np.random.default_rng(seed)
    if len(docs) > max_docs:
        docs = [docs[i] for i in rng.choice(len(docs), max_docs, replace=False)]
    vocab = sorted({w for ws in topic_words for w in ws})
    if not vocab or not docs:
        return {"npmi_mean": None, "npmi_median": None}
    cv = CountVectorizer(vocabulary=vocab, ngram_range=(1, 2), binary=True, stop_words=STOP, token_pattern=TOKEN_PATTERN)
    D = cv.transform(docs).tocsc()
    col = {w: i for i, w in enumerate(cv.get_feature_names_out())}
    n = D.shape[0]
    scores = []
    for ws in topic_words:
        idx = [col[w] for w in ws if w in col]
        if len(idx) < 2:
            continue
        sub = D[:, idx].toarray().astype(np.float32)
        p = sub.mean(0)
        co = (sub.T @ sub) / n
        vals = []
        for i in range(len(idx)):
            for j in range(i + 1, len(idx)):
                if p[i] <= 0 or p[j] <= 0 or co[i, j] <= 0:
                    vals.append(-1.0 if (p[i] > 0 and p[j] > 0) else 0.0)
                else:
                    vals.append(float(np.log(co[i, j] / (p[i] * p[j])) / -np.log(co[i, j])))
        scores.append(np.mean(vals))
    return {"npmi_mean": float(np.mean(scores)) if scores else None, "npmi_median": float(np.median(scores)) if scores else None}


def external_tag_agreement(tags: list[list[str]], topics: np.ndarray, min_tag_repos: int = 50) -> dict:
    """Accord avec les topics GitHub (étiquettes posées à la main par les auteurs), indicatif : chaque repo est représenté par son tag
    le plus fréquent dans le corpus (parmi les tags d'au moins `min_tag_repos` repos). Homogénéité : un topic ne mélange pas les tags ;
    complétude : un tag ne se disperse pas sur plusieurs topics."""
    freq = Counter(t.lower() for ts in tags for t in set(ts))
    common = {t for t, c in freq.items() if c >= min_tag_repos}
    y_true, y_pred = [], []
    for ts, t in zip(tags, topics):
        if t < 0:
            continue
        cands = [x.lower() for x in ts if x.lower() in common]
        if cands:
            y_true.append(max(cands, key=lambda x: freq[x])); y_pred.append(int(t))
    if len(y_true) < 100 or len(set(y_true)) < 2:
        return {"tag_homogeneity": None, "tag_completeness": None, "tag_v_measure": None, "tag_n_repos": len(y_true)}
    return {"tag_homogeneity": float(homogeneity_score(y_true, y_pred)), "tag_completeness": float(completeness_score(y_true, y_pred)),
            "tag_v_measure": float(v_measure_score(y_true, y_pred)), "tag_n_repos": len(y_true), "tag_n_labels": len(set(y_true))}


def distribution_quality(X: np.ndarray, topics: np.ndarray, centroids: np.ndarray, temperature: float, max_n: int = 20_000, seed: int = 0) -> dict:
    """Netteté des distributions et fiabilité du rattachement, mesurées sur un sous-échantillon."""
    rng = np.random.default_rng(seed)
    if len(X) > max_n:
        sel = rng.choice(len(X), max_n, replace=False)
        X, topics = X[sel], topics[sel]
    D = to_dist(X, centroids, temperature)
    cos = unit(X) @ centroids.T
    best = cos.max(1)
    out = {
        "top_prob_median": float(np.median(D.max(1))),
        "entropy_median": float(np.median(entropy(D))),
        "entropy_max": float(np.log(centroids.shape[0])),
        "topics_above_5pct_median": float(np.median((D > 0.05).sum(1))),
        "cos_nearest_centroid_median": float(np.median(best)),
    }
    m_in, m_out = topics >= 0, topics < 0
    out["cos_nearest_centroid_members"] = float(np.median(best[m_in])) if m_in.any() else None
    out["cos_nearest_centroid_outliers"] = float(np.median(best[m_out])) if m_out.any() else None
    out["agreement_bertopic_vs_distribution"] = float((topics[m_in] == D.argmax(1)[m_in]).mean()) if m_in.any() else None
    return out

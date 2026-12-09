"""Évaluation hors ligne de la recommandation : on cache une part des repos d'un profil, on recommande avec le reste, on regarde
si les repos cachés ressortent. Comparaison avec deux références : kNN sur les embeddings (sans topics) et popularité (étoiles).

Limites à garder en tête : un profil ne liste que ses repos étoilés / possédés / suivis (au plus 50 par relation) : un repo
recommandé et absent de cette liste n'est pas forcément mauvais. Avec peu de profils, les chiffres sont indicatifs ; ce qui compte
est la COMPARAISON entre versions et avec les références, à profils identiques.
"""
import json
import math

import numpy as np

from .serving import recommend as rec
from .serving.runtime import get_runtime
from .training import metrics

KS = (5, 10, 20)


def _ranked(items: list[dict]) -> list[str]:
    return [i["id"] for i in items]


def _scores(ranked: list[str], relevant: set, k: int) -> dict:
    top = ranked[:k]
    hits = [1 if r in relevant else 0 for r in top]
    dcg = sum(h / math.log2(i + 2) for i, h in enumerate(hits))
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return {"hit": 1.0 if any(hits) else 0.0, "recall": sum(hits) / len(relevant), "ndcg": dcg / idcg if idcg else 0.0}


def _popular(conn, n: int = 400) -> list[dict]:
    with conn.cursor() as cur:
        cur.execute("SELECT r.id, r.stars FROM github.repositories r JOIN embedding.repo_embeddings e ON e.repository_id = r.id "
                    "ORDER BY r.stars DESC, r.id LIMIT %s", (n,))
        rows = cur.fetchall()
    conn.commit()
    return [{"id": r[0], "stars": r[1]} for r in rows]


def _embeddings(conn, ids: list[str]) -> dict:
    if not ids:
        return {}
    with conn.cursor() as cur:
        cur.execute("SELECT repository_id, embedding::real[] FROM embedding.repo_embeddings WHERE repository_id = ANY(%s)", (ids,))
        out = {r[0]: np.asarray(r[1], dtype=np.float32) for r in cur.fetchall()}
    conn.commit()
    return out


def _list_stats(conn, items: list[dict], stars_by_id: dict | None = None) -> dict:
    """Diversité intra-liste (1 - cosinus moyen entre paires) et popularité médiane (log10 des étoiles)."""
    ids = _ranked(items)
    emb = _embeddings(conn, ids)
    vs = [emb[i] for i in ids if i in emb]
    div = None
    if len(vs) >= 2:
        V = metrics.unit(np.vstack(vs))
        S = V @ V.T
        div = float(1 - (S.sum() - len(vs)) / (len(vs) * (len(vs) - 1)))
    stars = [(i.get("stars") if i.get("stars") is not None else (stars_by_id or {}).get(i["id"], 0)) or 0 for i in items]
    return {"diversity": div, "log10_stars_median": float(np.median(np.log10(np.asarray(stars) + 1))) if stars else None}


def evaluate(conn, job, model_id: int, params: dict) -> dict:
    mask_frac = float(params.get("mask_frac", 0.25))
    min_repos = int(params.get("min_repos", 8))
    seed = int(params.get("seed", 42))
    max_profiles = int(params.get("max_profiles", 200))
    rt = get_runtime(conn, model_id)
    popular = _popular(conn)
    with conn.cursor() as cur:
        cur.execute("SELECT login FROM profiles.profiles ORDER BY login LIMIT %s", (max_profiles,))
        logins = [r[0] for r in cur.fetchall()]
    conn.commit()
    job.event(f"{len(logins)} profils candidats (au moins {min_repos} repos avec embedding, {mask_frac:.0%} cachés)")
    rng = np.random.default_rng(seed)
    acc = {m: {k: {"hit": [], "recall": [], "ndcg": []} for k in KS} for m in ("model", "knn_baseline", "popularity_baseline")}
    stats = {m: {"diversity": [], "log10_stars_median": [], "ids": set(), "n_slots": 0} for m in acc}
    per_profile, n_topics_per_list = [], []
    for n, login in enumerate(logins):
        job.progress(n / max(len(logins), 1), "evaluation", f"profil {n + 1}/{len(logins)}")
        try:
            prof = rec.fetch_profile(conn, login)
        except (rec.ProfileNotReady, rec.ProfileNotFound):
            continue
        if len(prof.ids) < min_repos:
            continue
        n_mask = max(2, int(round(mask_frac * len(prof.ids))))
        mask = np.zeros(len(prof.ids), bool)
        mask[rng.choice(len(prof.ids), n_mask, replace=False)] = True
        visible = prof.subset(~mask)
        masked_ids = {prof.ids[i] for i in np.where(mask)[0]}
        if rt.algorithm == "bertopic":                                      # un repo caché hors du corpus rattaché serait injoignable : on l'écarte
            with conn.cursor() as cur:
                cur.execute("SELECT repository_id FROM topics.repo_assignments WHERE model_id = %s AND repository_id = ANY(%s)", (model_id, list(masked_ids)))
                masked_ids &= {r[0] for r in cur.fetchall()}
            conn.commit()
        if not masked_ids:
            continue
        exclude = set(prof.all_ids) - masked_ids
        row = {"login": login, "n_visible": len(visible.ids), "n_relevant": len(masked_ids)}
        for method in acc:
            for k in KS:
                if method == "model":
                    r = rec.recommend(conn, rt, visible, k, exclude=exclude, filters=False, explain=False)
                elif method == "knn_baseline":
                    r = rec.recommend_knn(conn, visible, k, exclude=exclude, filters=False)
                else:
                    r = {"items": [p for p in popular if p["id"] not in exclude][:k]}
                s = _scores(_ranked(r["items"]), masked_ids, k)
                for key, val in s.items():
                    acc[method][k][key].append(val)
                if k == KS[1]:
                    row[method] = {"hit": s["hit"], "recall": round(s["recall"], 3)}
                if k == KS[-1]:
                    st = _list_stats(conn, r["items"], {p["id"]: p["stars"] for p in popular})
                    for key in ("diversity", "log10_stars_median"):
                        if st[key] is not None:
                            stats[method][key].append(st[key])
                    stats[method]["ids"].update(_ranked(r["items"])); stats[method]["n_slots"] += len(r["items"])
                    if method == "model" and rt.algorithm == "bertopic":
                        n_topics_per_list.append(len({i["interest"]["topic_id"] for i in r["items"]}))
        per_profile.append(row)

    n_profiles = len(per_profile)
    out = {"n_profiles": n_profiles, "mask_frac": mask_frac, "min_repos": min_repos, "ks": list(KS), "methods": {}}
    for method in acc:
        mm = {f"@{k}": {key: (float(np.mean(v)) if v else None) for key, v in acc[method][k].items()} for k in KS}
        st = stats[method]
        mm["coverage"] = len(st["ids"]) / st["n_slots"] if st["n_slots"] else None                 # 1 = aucune recommandation répétée d'un profil à l'autre
        mm["intra_list_diversity"] = float(np.mean(st["diversity"])) if st["diversity"] else None
        mm["log10_stars_median"] = float(np.mean(st["log10_stars_median"])) if st["log10_stars_median"] else None
        out["methods"][method] = mm
    if n_topics_per_list:
        out["model_topics_per_list"] = float(np.mean(n_topics_per_list))
    out["per_profile"] = per_profile
    if n_profiles < 10:
        out["caveat"] = f"{n_profiles} profil(s) seulement : les chiffres sont indicatifs. Ingérer davantage de profils (au moins une trentaine) pour comparer des versions."
    if n_profiles:
        with conn.cursor() as cur:
            cur.execute("INSERT INTO topics.evaluations (model_id, job_id, kind, params, metrics) VALUES (%s, %s, 'recommendation_offline', %s::jsonb, %s::jsonb)",
                        (model_id, job.job_id, json.dumps(params), json.dumps(out)))
        conn.commit()
    else:
        job.event("Aucun profil exploitable : évaluation non enregistrée.", "warning")
    return out

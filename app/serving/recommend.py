"""Repo recommendation for a GitHub profile (its starred / owned / followed repos, already ingested into profiles.*).

BERTopic: the user's distribution = weighted mean of the distributions of their repos; slots are shared between their
main interests (weights), then, within each topic, repos are ranked by embedding similarity to the profile center.
kNN baseline: the repos closest (cosine) to the profile center, with no notion of topic.
"""
import time
from dataclasses import dataclass, field

import numpy as np

from .. import config
from ..training import metrics
from . import quality as quality_mod
from .runtime import Runtime

REPO_COLS = ("r.id, r.name, r.full_name, r.description, r.url, r.homepage_url, r.open_graph_image_url, r.stars, r.forks, r.language, "
             "r.language_color, r.owner_login, r.owner_avatar_url, r.license_name, r.topics, r.is_archived, r.is_fork, r.created_at, r.pushed_at, "
             "r.default_branch, r.visibility, r.disk_usage_kb, r.languages, r.total_releases, r.total_issues_open, r.total_prs_open, "
             "r.total_watchers, r.last_commit_date")
_KEYS = ["id", "name", "full_name", "description", "url", "homepage_url", "open_graph_image_url", "stars", "forks", "language",
         "language_color", "owner_login", "owner_avatar_url", "license_name", "topics", "is_archived", "is_fork", "created_at", "pushed_at",
         "default_branch", "visibility", "disk_usage_kb", "languages", "total_releases", "total_issues_open", "total_prs_open",
         "total_watchers", "last_commit_date"]
FILTERS = " AND COALESCE(r.is_fork, false) = false AND COALESCE(r.is_archived, false) = false AND COALESCE(r.is_disabled, false) = false"


class ProfileNotFound(LookupError):
    pass


class ProfileNotReady(RuntimeError):
    """Known profile but none of its repos has an embedding yet (the encoder has not run)."""
    def __init__(self, msg, info):
        super().__init__(msg)
        self.info = info


@dataclass
class ProfileData:
    login: str | None
    ids: list = field(default_factory=list)          # repos WITH an embedding (the ones used for the computation)
    names: list = field(default_factory=list)
    X: np.ndarray | None = None
    weights: np.ndarray | None = None
    relations: list = field(default_factory=list)
    all_ids: set = field(default_factory=set)        # all the profile's repos (never to be recommended), embedded or not
    n_total: int = 0

    @property
    def n_pending(self) -> int:
        return self.n_total - len(self.ids)

    def subset(self, mask: np.ndarray) -> "ProfileData":
        idx = np.where(mask)[0]
        return ProfileData(self.login, [self.ids[i] for i in idx], [self.names[i] for i in idx], self.X[idx], self.weights[idx],
                           [self.relations[i] for i in idx], set(self.all_ids), self.n_total)


def _vec(v) -> str:
    return "[" + ",".join(f"{x:.7g}" for x in v) + "]"


def _row(cols, row) -> dict:
    d = dict(zip(cols, row))
    for k in ("created_at", "pushed_at", "last_commit_date"):
        if d.get(k) is not None:
            d[k] = d[k].isoformat()
    return d


def fetch_profile(conn, login: str) -> ProfileData:
    with conn.cursor() as cur:
        cur.execute("SELECT 1 FROM profiles.profiles WHERE login = %s", (login,))
        if cur.fetchone() is None:
            conn.commit()
            raise ProfileNotFound(login)
        cur.execute("SELECT pr.repository_id, r.full_name, array_agg(DISTINCT pr.relation), e.embedding::real[] "
                    "FROM profiles.profile_repos pr JOIN github.repositories r ON r.id = pr.repository_id "
                    "LEFT JOIN embedding.repo_embeddings e ON e.repository_id = pr.repository_id "
                    "WHERE pr.login = %s GROUP BY pr.repository_id, r.full_name, e.embedding", (login,))
        rows = cur.fetchall()
    conn.commit()
    p = ProfileData(login=login, n_total=len(rows), all_ids={r[0] for r in rows})
    vecs, w = [], []
    for rid, name, rels, emb in rows:
        if emb is None:
            continue
        p.ids.append(rid); p.names.append(name); p.relations.append(list(rels))
        vecs.append(emb); w.append(max(config.RELATION_WEIGHTS.get(r, 0.5) for r in rels))
    if not p.ids:
        raise ProfileNotReady("None of this profile's repos has an embedding yet.", {"n_repos": p.n_total, "n_embedded": 0})
    p.X = np.asarray(vecs, dtype=np.float32)
    p.weights = np.asarray(w, dtype=np.float64)
    return p


def profile_from_names(conn, full_names: list[str]) -> ProfileData:
    """Ad hoc profile built from `owner/repo` names (same weight for all)."""
    with conn.cursor() as cur:
        cur.execute("SELECT r.id, r.full_name, e.embedding::real[] FROM github.repositories r "
                    "LEFT JOIN embedding.repo_embeddings e ON e.repository_id = r.id WHERE lower(r.full_name) = ANY(%s)",
                    ([n.lower() for n in full_names],))
        rows = cur.fetchall()
    conn.commit()
    p = ProfileData(login=None, n_total=len(rows), all_ids={r[0] for r in rows})
    vecs = []
    for rid, name, emb in rows:
        if emb is None:
            continue
        p.ids.append(rid); p.names.append(name); p.relations.append([]); vecs.append(emb)
    if not p.ids:
        raise ProfileNotReady("None of these repos is known with an embedding.", {"n_repos": len(rows), "n_embedded": 0})
    p.X = np.asarray(vecs, dtype=np.float32)
    p.weights = np.ones(len(p.ids))
    return p


def center(prof: ProfileData) -> np.ndarray:
    c = (metrics.unit(prof.X) * prof.weights[:, None]).sum(0)
    return c / max(np.linalg.norm(c), 1e-12)


def profile_distribution(rt: Runtime, prof: ProfileData) -> np.ndarray:
    D = metrics.to_dist(prof.X, rt.C, rt.T)
    return (D * prof.weights[:, None]).sum(0) / prof.weights.sum()


def interests(rt: Runtime, d: np.ndarray, n: int) -> list[dict]:
    """Main visible interests (hidden topics excluded), weights renormalized."""
    dv = np.where(rt.hidden, 0.0, d)
    if dv.sum() <= 0:
        return []
    dv = dv / dv.sum()
    top = np.argsort(-dv)[:n]
    return [{"topic_id": int(t), "label": rt.topic_label(int(t)), "words": rt.words[int(t)][:8], "weight": round(float(dv[t]), 4)} for t in top if dv[t] > 0]


def _filters_sql(filters: bool, owner: str | None) -> tuple[str, list]:
    sql = FILTERS if filters else ""
    args = []
    if owner:
        sql += " AND lower(COALESCE(r.owner_login, '')) <> %s"
        args.append(owner.lower())
    return sql, args


def _bertopic_candidates(conn, rt, topic_id, c, min_p, limit, exclude, filters, owner, readable: bool = False) -> list[dict]:
    fsql, fargs = _filters_sql(filters, owner)
    sql = (f"SELECT {REPO_COLS}, 1 - (e.embedding <=> %s::vector) AS score, rt.prob FROM topics.repo_topics rt "
           "JOIN github.repositories r ON r.id = rt.repository_id JOIN embedding.repo_embeddings e ON e.repository_id = rt.repository_id "
           f"WHERE rt.model_id = %s AND rt.topic_id = %s AND rt.prob >= %s AND r.id <> ALL(%s){fsql} "
           "ORDER BY e.embedding <=> %s::vector LIMIT %s")
    cv = _vec(c)
    with conn.cursor() as cur:
        cur.execute(sql, [cv, rt.model_id, topic_id, min_p, list(exclude), *fargs, cv, limit * (config.CANDIDATE_OVERFETCH if readable else 1)])
        rows = cur.fetchall()
    conn.commit()
    items = [{**_row(_KEYS, r[:len(_KEYS)]), "score": float(r[len(_KEYS)]), "topic_prob": float(r[len(_KEYS) + 1])} for r in rows]
    return quality_mod.keep_readable(conn, items, limit) if readable else items


def recommend_bertopic(conn, rt: Runtime, prof: ProfileData, k: int = 15, n_topics: int = 4, min_p: float = 0.3,
                       exclude: set | None = None, filters: bool = True, owner: str | None = None, readable: bool = False) -> dict:
    exclude = set(prof.all_ids if exclude is None else exclude)
    d = profile_distribution(rt, prof)
    cos_best = (metrics.unit(prof.X) @ rt.C.T).max(1)
    ints = interests(rt, d, n_topics)
    out = {"interests": ints, "items": [], "profile_confidence": round(float(np.median(cos_best)), 4)}
    if not ints:
        return out
    w = np.array([i["weight"] for i in ints]); w = w / w.sum()
    slots = np.maximum(1, np.round(w * k)).astype(int)
    c = center(prof)
    pools = [_bertopic_candidates(conn, rt, i["topic_id"], c, min_p, k + 5, exclude, filters, owner, readable) for i in ints]
    chosen, seen = [[] for _ in ints], set()
    total = 0
    for j, (pool, n) in enumerate(zip(pools, slots)):                  # 1st pass: the slots of each interest
        for it in pool:
            if len(chosen[j]) >= n or total >= k:
                break
            if it["id"] in seen:
                continue
            chosen[j].append(it); seen.add(it["id"]); total += 1
    if total < k:                                                      # 2nd pass: remaining slots go to the best candidates not yet chosen
        rest = sorted((dict(it, _j=j) for j, pool in enumerate(pools) for it in pool if it["id"] not in seen), key=lambda x: -x["score"])
        for it in rest:
            if total >= k:
                break
            if it["id"] in seen:
                continue
            chosen[it.pop("_j")].append(it); seen.add(it["id"]); total += 1
    items = []
    for r in range(max((len(c_) for c_ in chosen), default=0)):         # interleaving: the top of the list covers all interests
        for j, lst in enumerate(chosen):
            if r < len(lst):
                items.append({**lst[r], "interest": {"topic_id": ints[j]["topic_id"], "label": ints[j]["label"], "weight": ints[j]["weight"]}})
    out["items"] = items
    return out


def recommend_knn(conn, prof: ProfileData, k: int = 15, exclude: set | None = None, filters: bool = True, owner: str | None = None,
                  readable: bool = False) -> dict:
    exclude = set(prof.all_ids if exclude is None else exclude)
    fsql, fargs = _filters_sql(filters, owner)
    cv = _vec(center(prof))
    sql = (f"SELECT {REPO_COLS}, 1 - (e.embedding <=> %s::vector) AS score FROM embedding.repo_embeddings e "
           f"JOIN github.repositories r ON r.id = e.repository_id WHERE r.id <> ALL(%s){fsql} ORDER BY e.embedding <=> %s::vector LIMIT %s")
    with conn.cursor() as cur:
        cur.execute(sql, [cv, list(exclude), *fargs, cv, k * (config.CANDIDATE_OVERFETCH if readable else 1)])
        rows = cur.fetchall()
    conn.commit()
    items = [{**_row(_KEYS, r[:len(_KEYS)]), "score": float(r[len(_KEYS)])} for r in rows]
    return {"interests": [], "items": quality_mod.keep_readable(conn, items, k) if readable else items}


def add_similar_to(conn, prof: ProfileData, items: list[dict]) -> None:
    """For each recommended repo: the profile repo it is closest to ("because you follow X")."""
    if not items:
        return
    with conn.cursor() as cur:
        cur.execute("SELECT repository_id, embedding::real[] FROM embedding.repo_embeddings WHERE repository_id = ANY(%s)", ([i["id"] for i in items],))
        emb = {r[0]: r[1] for r in cur.fetchall()}
    conn.commit()
    P = metrics.unit(prof.X)
    for it in items:
        v = emb.get(it["id"])
        if v is None:
            continue
        s = P @ (np.asarray(v, dtype=np.float32) / max(np.linalg.norm(v), 1e-12))
        j = int(np.argmax(s))
        it["similar_to"] = {"full_name": prof.names[j], "score": round(float(s[j]), 4)}


def recommend(conn, rt: Runtime, prof: ProfileData, k: int = 15, **kw) -> dict:
    """`quality=True`: the interests are computed from the informative repos of the profile only, and only repos with a usable README
    are recommended (see quality.py). The offline evaluation keeps the default (False) so that its metrics stay comparable."""
    t0 = time.perf_counter()
    k = max(1, min(int(k), config.MAX_K))
    report = None
    use_quality = bool(kw.get("quality", False))
    if use_quality:
        prof, report = quality_mod.select_profile_repos(conn, rt, prof)
    if rt.algorithm == "bertopic":
        res = recommend_bertopic(conn, rt, prof, k, readable=use_quality, **{x: kw[x] for x in ("n_topics", "min_p", "filters", "owner", "exclude") if x in kw})
    else:
        res = recommend_knn(conn, prof, k, readable=use_quality, **{x: kw[x] for x in ("filters", "owner", "exclude") if x in kw})
    if kw.get("explain", True):
        add_similar_to(conn, prof, res["items"])
    if report:
        res["quality"] = report
    res["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return res

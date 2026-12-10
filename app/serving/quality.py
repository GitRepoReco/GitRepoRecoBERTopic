"""Quality of the repos a recommendation relies on.

Two filters, both based on the README as the training sees it (`textprep.clean_readme`):
- profile side: only the profile repos that have a usable README (and a real topic) define its interests and its center;
- candidate side: only repos with a usable README are recommended.
If too few profile repos remain, the best remaining ones complete the set (and the report says so) instead of failing.
"""
import numpy as np

from .. import config
from ..training import metrics
from ..training.textprep import clean_readme

LATEST_README = ("SELECT repository_id, left(content, 4000) FROM github.readmes WHERE id IN ("
                 "SELECT DISTINCT ON (repository_id) id FROM github.readmes WHERE repository_id = ANY(%s) AND content IS NOT NULL "
                 "ORDER BY repository_id, collected_at DESC NULLS LAST, id DESC)")


def readme_lengths(conn, ids: list) -> dict:
    """{repository_id: length of the cleaned latest README}; a repo without README is absent (= 0)."""
    if not ids:
        return {}
    with conn.cursor() as cur:
        cur.execute(LATEST_README, (list(ids),))
        rows = cur.fetchall()
    conn.commit()
    return {rid: len(clean_readme(text, 4000)) for rid, text in rows}


def select_profile_repos(conn, rt, prof, min_chars: int | None = None, min_keep: int | None = None):
    """(profile restricted to its informative repos, report). Never empty: see the fallback."""
    min_chars = config.MIN_README_CHARS if min_chars is None else min_chars
    min_keep = config.QUALITY_MIN_KEEP if min_keep is None else min_keep
    n = len(prof.ids)
    lengths = readme_lengths(conn, prof.ids)
    size = np.array([lengths.get(i, 0) for i in prof.ids])
    has_text = size >= min_chars
    if rt.algorithm == "bertopic" and rt.hidden is not None and rt.hidden.any():
        D = metrics.to_dist(prof.X, rt.C, rt.T)
        topical = D[:, rt.hidden].sum(1) < config.MAX_HIDDEN_MASS
    else:
        topical = np.ones(n, bool)
    keep = has_text & topical
    fallback = False
    if keep.sum() < min(min_keep, n):
        fallback = True                       # not enough good repos: complete with the ones that have the most text
        order = np.argsort(-(size + 1_000_000 * keep))
        keep = np.zeros(n, bool)
        keep[order[:min(min_keep, n)]] = True
    report = {"n_repos": prof.n_total, "n_embedded": n, "n_used": int(keep.sum()),
              "n_excluded_no_readme": int((~has_text).sum()), "n_excluded_off_topic": int((has_text & ~topical).sum()),
              "fallback": fallback, "min_readme_chars": min_chars}
    return (prof if keep.all() else prof.subset(keep)), report


def keep_readable(conn, items: list[dict], limit: int, min_chars: int | None = None) -> list[dict]:
    """The first `limit` candidates (order kept) whose README is usable."""
    min_chars = config.MIN_README_CHARS if min_chars is None else min_chars
    lengths = readme_lengths(conn, [it["id"] for it in items])
    return [it for it in items if lengths.get(it["id"], 0) >= min_chars][:limit]

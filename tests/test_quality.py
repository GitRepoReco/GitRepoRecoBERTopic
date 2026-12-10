"""Tests without a database: which repos of a profile are used, which candidates are kept."""
import numpy as np
import pytest

from app import config
from app.serving import quality, recommend as rec
from app.serving.runtime import Runtime
from app.training import metrics


def _prof(n, names=None):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 768)).astype(np.float32)
    ids = [f"R{i}" for i in range(n)]
    return rec.ProfileData("alice", ids, names or [f"o/r{i}" for i in range(n)], X, np.ones(n), [["starred"]] * n, set(ids) | {"EMPTY_NOT_EMBEDDED"}, n + 1)


def _rt(hidden=None):
    rng = np.random.default_rng(1)
    C = metrics.unit(rng.normal(size=(5, 768)).astype(np.float32))
    return Runtime(1, "m", "bertopic", {}, C, 0.05, [["w"]] * 5, [None] * 5, np.array(hidden if hidden is not None else [False] * 5))


@pytest.fixture
def lengths(monkeypatch):
    table = {}
    monkeypatch.setattr(quality, "readme_lengths", lambda conn, ids: {i: table[i] for i in ids if i in table})
    return table


def test_repos_without_usable_readme_are_left_out(lengths):
    prof = _prof(6)
    lengths.update({"R0": 900, "R1": 0, "R2": 450, "R3": 50, "R4": 1200})            # R1 empty, R3 too short, R5 no README at all
    used, rep = quality.select_profile_repos(None, _rt(), prof)
    assert used.ids == ["R0", "R2", "R4"] and used.X.shape == (3, 768) and used.weights.shape == (3,)
    assert rep["n_used"] == 3 and rep["n_excluded_no_readme"] == 3 and rep["fallback"] is False and rep["n_repos"] == 7
    assert used.all_ids == prof.all_ids                                                 # excluded repos are still never recommended


def test_all_good_profile_is_returned_untouched(lengths):
    prof = _prof(4)
    lengths.update({f"R{i}": 500 for i in range(4)})
    used, rep = quality.select_profile_repos(None, _rt(), prof)
    assert used is prof and rep["n_used"] == 4 and rep["n_excluded_no_readme"] == 0


def test_fallback_completes_with_the_most_informative_repos(lengths):
    prof = _prof(6)
    lengths.update({"R1": 300, "R2": 120, "R3": 80, "R4": 20})                         # only R1 reaches the threshold
    used, rep = quality.select_profile_repos(None, _rt(), prof)
    assert rep["fallback"] is True and used.ids == ["R1", "R2", "R3"]                  # the good one first, then the longest texts


def test_profile_without_any_text_is_still_served(lengths):
    prof = _prof(5)
    used, rep = quality.select_profile_repos(None, _rt(), prof)
    assert len(used.ids) == 3 and rep["fallback"] is True


def test_small_profile_cannot_lose_everything(lengths):
    prof = _prof(2)
    used, rep = quality.select_profile_repos(None, _rt(), prof)
    assert len(used.ids) == 2


def test_repos_that_belong_to_hidden_topics_are_left_out(lengths):
    rt = _rt(hidden=[False, False, False, False, True])
    prof = _prof(5)
    prof.X[0] = rt.C[4]                                                                 # exactly the hidden (noise) topic
    prof.X[1:] = rt.C[:4]
    lengths.update({f"R{i}": 800 for i in range(5)})
    used, rep = quality.select_profile_repos(None, rt, prof, min_keep=1)
    assert "R0" not in used.ids and rep["n_excluded_off_topic"] == 1 and rep["n_used"] == 4


def test_candidates_without_readme_are_dropped_in_order(lengths):
    items = [{"id": f"C{i}"} for i in range(6)]
    lengths.update({"C0": 0, "C1": 500, "C2": 100, "C3": 700, "C4": 900})
    kept = quality.keep_readable(None, items, limit=2)
    assert [i["id"] for i in kept] == ["C1", "C3"]
    assert [i["id"] for i in quality.keep_readable(None, items, limit=10, min_chars=50)] == ["C1", "C2", "C3", "C4"]


def test_defaults():
    assert config.MIN_README_CHARS == 200 and config.QUALITY_MIN_KEEP == 3 and config.CANDIDATE_OVERFETCH >= 2

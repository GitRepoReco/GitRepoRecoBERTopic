"""Tests without a database: metrics, parameters, authentication (cache)."""
import numpy as np
import pytest

from app import auth, config
from app.params import DEFAULTS, TrainParams, schema
from app.training import metrics
from app.training.textprep import build_doc, clean_readme


def test_distribution_is_a_probability_and_favours_nearest_centroid():
    rng = np.random.default_rng(0)
    C = metrics.unit(rng.normal(size=(6, 768)).astype(np.float32))
    X = C[2][None, :] + rng.normal(size=(1, 768)).astype(np.float32) * 0.02
    D = metrics.to_dist(X, C, 0.005)
    assert D.shape == (1, 6) and abs(D.sum() - 1) < 1e-5 and D.argmax() == 2


def test_temperature_controls_sharpness():
    rng = np.random.default_rng(1)
    C = metrics.unit(rng.normal(size=(30, 768)).astype(np.float32))
    X = metrics.unit(C[:5] + rng.normal(size=(5, 768)).astype(np.float32) * 0.05)
    assert metrics.to_dist(X, C, 0.002).max(1).mean() > metrics.to_dist(X, C, 0.05).max(1).mean()


def test_npmi_is_higher_for_cooccurring_words():
    docs = ["alpha beta gamma"] * 40 + ["delta epsilon zeta"] * 40
    good = metrics.npmi_coherence(docs, [["alpha", "beta", "gamma"], ["delta", "epsilon", "zeta"]])["npmi_mean"]
    bad = metrics.npmi_coherence(docs, [["alpha", "delta", "zeta"], ["beta", "epsilon", "gamma"]])["npmi_mean"]
    assert good > 0.9 and bad < 0.0


def test_clean_readme_removes_noise():
    t = clean_readme("# Title\n![b](http://x/y.svg) [site](http://z) `code` <b>bold</b> ```\nrm -rf\n``` hello world http://u.rs", 500)
    assert "http" not in t and "rm -rf" not in t and "<b>" not in t and "hello world" in t and "site" in t


def test_build_doc_handles_nulls():
    assert build_doc("my-repo_x", None, None, None, 100) == "my repo x"


def test_train_params_bounds_and_schema():
    assert TrainParams().model_dump() == DEFAULTS
    with pytest.raises(Exception):
        TrainParams(min_cluster_size=1)
    with pytest.raises(Exception):
        TrainParams(unknown=1)
    s = schema()
    assert s["min_cluster_size"]["min"] == 5 and s["min_cluster_size"]["default"] == 30 and s["cluster_selection"]["choices"] == ["leaf", "eom"]
    assert s["evaluate_holdout"]["type"] == "bool" and s["temperature"]["type"] == "float"


def test_auth_cache_and_negative_cache(monkeypatch):
    auth.clear_cache()
    calls = []

    def fake(token):
        calls.append(token)
        return {"id": 1, "username": "u", "role": "admin"} if token == "good" else None
    monkeypatch.setattr(auth, "_fetch_me", fake)
    for _ in range(3):
        assert auth.authenticate("good")["role"] == "admin"
        assert auth.authenticate("bad") is None
    assert calls == ["good", "bad"]                      # a single call per token as long as the cache is valid
    monkeypatch.setattr(config, "AUTH_CACHE_SECONDS", 0.0)
    auth.clear_cache()
    auth.authenticate("good"); auth.authenticate("good")
    assert calls.count("good") == 3                      # cache disabled: the analyzer is called again
    auth.clear_cache()

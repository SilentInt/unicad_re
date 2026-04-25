"""Tests for the Galaxy anomaly detection model."""

from __future__ import annotations

import numpy as np
import torch

from unicad_re import Galaxy, GalaxyConfig
from unicad_re.gof import GOFScorer

# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


def test_galaxy_fit_predict():
    """Full pipeline on random data — must run without error."""
    cfg = GalaxyConfig(
        n_clusters=3,
        pretrain_epochs=5,
        em_iters=1,
        finetune_steps=5,
        pretrain_batch_size=256,
        device="cpu",
    )
    model = Galaxy(cfg)

    rng = np.random.default_rng(0)
    X_train = rng.standard_normal((500, 10))
    X_test = rng.standard_normal((50, 10))

    model.fit(X_train)
    scores = model.predict(X_test)

    assert scores.shape == (50,)
    assert np.all(np.isfinite(scores))


def test_anomalies_score_higher():
    """Points far from clusters should get higher anomaly scores."""
    cfg = GalaxyConfig(
        n_clusters=3,
        pretrain_epochs=10,
        em_iters=1,
        finetune_steps=5,
        device="cpu",
    )
    model = Galaxy(cfg)

    rng = np.random.default_rng(42)
    centres = [np.zeros(5), np.ones(5) * 3, np.ones(5) * -3]
    X_train = np.vstack([c + rng.standard_normal((200, 5)) * 0.3 for c in centres])

    model.fit(X_train)

    X_normal = np.vstack([c + rng.standard_normal((20, 5)) * 0.3 for c in centres])
    X_anomaly = rng.standard_normal((60, 5)) * 10

    scores_normal = model.predict(X_normal)
    scores_anomaly = model.predict(X_anomaly)

    assert scores_normal.shape == (60,)
    assert scores_anomaly.shape == (60,)
    assert scores_anomaly.mean() > scores_normal.mean()


def test_reproducibility():
    """Same seed produces same results."""
    cfg = GalaxyConfig(
        n_clusters=2,
        pretrain_epochs=3,
        em_iters=1,
        finetune_steps=2,
        seed=123,
        device="cpu",
    )
    rng = np.random.default_rng(99)
    X = rng.standard_normal((200, 6))

    scores1 = Galaxy(cfg).fit(X).predict(X)
    scores2 = Galaxy(cfg).fit(X).predict(X)
    np.testing.assert_allclose(scores1, scores2, rtol=1e-5)


def test_config_device_auto():
    cfg = GalaxyConfig(device="auto")
    assert cfg.torch_device in (torch.device("cpu"), torch.device("cuda"))


# ---------------------------------------------------------------------------
# GOF formula verification
# ---------------------------------------------------------------------------


def test_gof_scalar_score_manual():
    """Manually verify scalar GOF score with known values."""
    scorer = GOFScorer(device="cpu")

    # 1 cluster, 2D, identity covariance, uniform weight
    feat = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    means = torch.tensor([[0.0, 0.0]], dtype=torch.float32)
    covars = torch.ones(1, 2, dtype=torch.float32)
    weights = torch.tensor([[1.0]], dtype=torch.float32)

    score = scorer.get_score(feat, means, covars, weights, score_type="scalar")

    # Manual calculation:
    # maha for [1,0] vs [0,0] = (1-0)^2/1 + (0-0)^2/1 = 1.0
    # maha for [0,1] vs [0,0] = (0-0)^2/1 + (1-0)^2/1 = 1.0
    # det_covars = 1*1 = 1
    # braces = 1 + 1 = 2
    # denom = pi * sqrt(1) * 2 = 2*pi
    # forces = 1 / (2*pi)
    # sum(forces) = 1/(2*pi)
    # score = 1 / (1/(2*pi)) = 2*pi
    expected = 2 * np.pi
    np.testing.assert_allclose(score, [expected, expected], rtol=1e-5)


def test_gof_vector_score_manual():
    """Manually verify vector GOF score: point between two clusters."""
    scorer = GOFScorer(device="cpu")

    # Two clusters along x-axis, point exactly in between
    feat = torch.tensor([[0.0, 0.0]], dtype=torch.float32)
    means = torch.tensor([[-1.0, 0.0], [1.0, 0.0]], dtype=torch.float32)
    covars = torch.ones(2, 2, dtype=torch.float32)
    weights = torch.tensor([[0.5, 0.5]], dtype=torch.float32)

    score = scorer.get_score(feat, means, covars, weights, score_type="vector")

    # Forces equal magnitude but opposite direction => resultant ~ 0
    # => score very large (near-inf)
    assert score[0] > 1e6


def test_scalar_vs_vector_boundary():
    """Vector mode gives much higher scores when forces cancel."""
    scorer = GOFScorer(device="cpu")

    feat = torch.tensor([[0.0, 0.0]], dtype=torch.float32)
    means = torch.tensor([[-1.0, 0.0], [1.0, 0.0]], dtype=torch.float32)
    covars = torch.ones(2, 2, dtype=torch.float32)
    weights = torch.tensor([[0.5, 0.5]], dtype=torch.float32)

    score_scalar = scorer.get_score(feat, means, covars, weights, score_type="scalar")
    score_vector = scorer.get_score(feat, means, covars, weights, score_type="vector")

    # Vector score should be much larger (forces cancel)
    assert score_vector[0] > score_scalar[0]


def test_predict_score_alias():
    """predict_score should be an alias for predict."""
    cfg = GalaxyConfig(
        n_clusters=2,
        pretrain_epochs=3,
        em_iters=1,
        finetune_steps=2,
        device="cpu",
    )
    rng = np.random.default_rng(7)
    X = rng.standard_normal((200, 6))
    model = Galaxy(cfg).fit(X)

    s1 = model.predict(X)
    s2 = model.predict_score(X)
    np.testing.assert_array_equal(s1, s2)


def test_fit_without_pretrain():
    """Model should work even with pretrain=False."""
    cfg = GalaxyConfig(
        n_clusters=2,
        pretrain=False,
        em_iters=1,
        finetune_steps=3,
        device="cpu",
    )
    rng = np.random.default_rng(5)
    X = rng.standard_normal((200, 6))
    model = Galaxy(cfg)
    model.fit(X)
    scores = model.predict(X)
    assert scores.shape == (200,)
    assert np.all(np.isfinite(scores))


def test_preprocess_row_norm():
    """Row-norm preprocessing should work."""
    cfg = GalaxyConfig(
        n_clusters=2,
        pretrain_epochs=3,
        em_iters=1,
        finetune_steps=2,
        preprocess="row-norm",
        device="cpu",
    )
    rng = np.random.default_rng(3)
    X = rng.standard_normal((200, 6))
    model = Galaxy(cfg).fit(X)
    scores = model.predict(X)
    assert scores.shape == (200,)


def test_preprocess_none():
    """No preprocessing should work."""
    cfg = GalaxyConfig(
        n_clusters=2,
        pretrain_epochs=3,
        em_iters=1,
        finetune_steps=2,
        preprocess="none",
        device="cpu",
    )
    rng = np.random.default_rng(3)
    X = rng.standard_normal((200, 6))
    model = Galaxy(cfg).fit(X)
    scores = model.predict(X)
    assert scores.shape == (200,)


def test_adbench_adapter():
    """GalaxyADBench should match the ADBench interface."""
    from unicad_re.adapter import GalaxyADBench

    clf = GalaxyADBench(
        seed=42,
        n_clusters=2,
        pretrain_epochs=3,
        em_iters=1,
        finetune_steps=2,
        device="cpu",
    )
    rng = np.random.default_rng(7)
    X = rng.standard_normal((200, 6))
    y = np.zeros(200)

    clf.fit(X, y)
    scores = clf.predict_score(X)
    assert scores.shape == (200,)
    assert np.all(np.isfinite(scores))

    # model_name attribute
    assert clf.model_name == "Galaxy"

"""Task 3.9: ERS must use the fold detector in CV, never silently fall back to frozen."""
import numpy as np
import pytest

from experiments.v3_residual.common import ResidualDetector
from models.trust.explanation_reliability import ExplanationReliabilityEstimator


def test_residual_detector_to_checkpoint_roundtrip():
    """to_checkpoint() produces the dict format ERS consumes."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 5))
    det = ResidualDetector(alpha=1.0, n_top=3).fit(X, np.arange(200))
    chk = det.to_checkpoint()
    assert set(chk) == {"mu", "sd", "keep", "models"}
    assert np.asarray(chk["mu"]).shape == (5,)
    assert np.asarray(chk["sd"]).shape == (5,)
    assert np.asarray(chk["keep"]).dtype == bool
    assert len(chk["models"]) == 5
    for m in chk["models"]:
        assert "coef" in m and "intercept" in m
        assert isinstance(m["intercept"], float)


def test_ers_uses_fold_checkpoint_not_frozen():
    """When a checkpoint is passed, ERS must use it — not the frozen detector."""
    fold_mu = np.array([10.0, 20.0, 30.0])
    fold_sd = np.array([2.0, 3.0, 4.0])
    fold_keep = np.array([True, True, True])
    fold_models = [{"coef": np.zeros(3), "intercept": 0.0} for _ in range(3)]
    fold_checkpoint = {"mu": fold_mu, "sd": fold_sd, "keep": fold_keep, "models": fold_models}

    bg = np.zeros((5, 3))
    est = ExplanationReliabilityEstimator(
        checkpoint=fold_checkpoint, background_data=bg, n_draws=1, seed=0
    )
    # The estimator must hold OUR mu/sd, not the frozen one
    np.testing.assert_array_equal(est.checkpoint["mu"], fold_mu)
    np.testing.assert_array_equal(est.checkpoint["sd"], fold_sd)


def test_run_triage_cv_passes_fold_checkpoint():
    """Source-level guard: run_triage_cv.py must not call ERS with no checkpoint."""
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "experiments" / "run_triage_cv.py").read_text()
    # Must pass a checkpoint
    assert "ExplanationReliabilityEstimator(checkpoint=" in src, (
        "run_triage_cv.py must pass checkpoint= to ExplanationReliabilityEstimator "
        "(Task 3.9: fold isolation). Found a bare constructor call."
    )
    # Must NOT contain a bare constructor call
    assert "ExplanationReliabilityEstimator().compute_ers" not in src, (
        "run_triage_cv.py still calls ExplanationReliabilityEstimator() with no checkpoint — "
        "this loads the frozen detector and leaks the held-out fold (Task 3.9)."
    )
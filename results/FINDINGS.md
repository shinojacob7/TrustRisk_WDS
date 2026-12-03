# FINDINGS

Records outcomes of the 24 October status report tasks as they are completed. Other team members append their sections.

## Task 3.9 — ERS fold isolation

**Status:** Done (2026-12-03)

**Problem:** In cross-validation, `experiments/run_triage_cv.py` line 107 called
`ExplanationReliabilityEstimator().compute_ers(Z)` with no `checkpoint` argument.
With no checkpoint, the class falls back to `models/detector/frozen_detector_checkpoint.pkl`,
which was fitted on all pool rows including the held-out normal block. ERS therefore
leaked the held-out fold into CV.

**Fix:**
1. Added `ResidualDetector.to_checkpoint()` in `experiments/v3_residual/common.py` —
   exports the fold detector in the dict format `ExplanationReliabilityEstimator` consumes
   (`{"mu", "sd", "keep", "models": [{"coef", "intercept"}, ...]}`).
2. `experiments/run_triage_cv.py` line 107 now passes
   `ExplanationReliabilityEstimator(checkpoint=det.to_checkpoint())`, i.e. the fold detector.
3. Regression test `tests/test_ers_fold_isolation.py` guards against re-introduction:
   - `to_checkpoint()` produces the expected dict shape
   - ERS stores the passed checkpoint (not the frozen one)
   - source-level check that `run_triage_cv.py` never calls ERS with a bare constructor

**Impact:** ERS values in CV no longer leak the held-out fold. Any prior CV results
that used the leaking version (committed at 20ca43e) are superseded by the next
CV run. The frozen detector itself is unchanged and is still used by
`run_trust_calibration.py` for the final test pipeline (correct behaviour there).

**Follow-up:** This fix must be in place before Task 3.5 (ablation) is run,
because ERS enters the ablation.
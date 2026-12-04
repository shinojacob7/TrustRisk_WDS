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




## Task 3.1 & 3.2 — FA Hours and Selection Rule Revision

**Status:** Done (2026-12-03)

**Problem:** The old selection rule allowed demoting attacks to the review queue to minimize event counts, causing the grid search to pick an edge case (w_pcs=0.30) that only sent 2/5 validation attacks and 1/7 test attacks to immediate action. Additionally, measuring false alarms by "events" hid the benefit of confidence gating.

**Fix:**
1. **Task 3.2:** Widened the grid (`w_pcs` 0.1-0.9, cutoffs 0.60-0.95) and pre-registered a strict rule: *All attacks must reach Action → Minimize Action FA Hours → Minimize Delay*. The new optimal CV configuration is `w_pcs=0.40`, `w_uqs=0.50`, `w_ers=0.10`, Action Cutoff `0.70`.
2. **Task 3.1:** Updated all CV, Test, and WNTR reports to prioritize **Action FA Hours**.

**Outcome (The Honest Headline):**
- On **Cross-Validation**, the new frozen gate reduced Action FA Hours from **76 h** (Persistence) to **10 h**, while successfully routing **5/5** attacks to immediate action.
- On the **Official Test Set**, the gate reduced Action FA Hours from **10 h** (Persistence) to **0 h** under Policy 3 (PCS), while routing **7/7** attacks to action.
- **Negative Finding:** On the test set, multi-term trust (Policy 4) demoted 4 attacks to review without reducing Action FA Hours beyond what PCS alone achieved. UQS/ERS gave no measurable benefit over calibrated confidence alone.

## Task 3.7 — Script-Generated Tables
**Status:** Done (2026-12-03)

All required tables are now generated directly by scripts into `results/tables/` (CSV and LaTeX) and accompanied by run manifests in `results/manifests/`. No numbers are hand-typed.
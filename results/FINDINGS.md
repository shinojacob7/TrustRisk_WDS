# TrustRisk-WDS — Experimental Findings

This document summarizes the current experimental evidence. Cross-validation, official BATADAL test evaluation, hydraulic risk analysis, and synthetic WNTR stress testing are reported separately because they use different evaluation settings.

## 1. Trust Routing vs. Persistence

On Dataset 04 leave-one-attack-event-out cross-validation, the selected full trust-gated policy (Policy 4; PCS/UQS/ERS weights 0.30/0.40/0.30, action cutoff 0.85) preserved all 5 attack events and recorded 4 Action-tier false-alarm events. Confidence-only gating (Policy 3) also preserved all 5 attacks but recorded 13 Action-tier false-alarm events. Policy 4 therefore reduced Action-tier false-alarm events by 9 compared with Policy 3, at the cost of increasing mean alert delay from 9.4 to 14.6 hours. On the official BATADAL test set, confidence-only gating preserved all 7 attacks in Action while routing all 3 false-alarm events to Review; full trust gating preserved all 7 across Action and Review but placed only 1 in Action. Thus, the full trust score changes alert prioritization but offers no additional Action false-alarm reduction over confidence-only gating on this test set.

**Evidence:** `results/v3/triage_cv_report.md`; `results/core_triage_experiment.md`.

## 2. Which Trust Signals Matter

In the official test-set ablation, removing PCS reduced attacks preserved to 5/7, while removing ERS reduced them to 3/7 and increased mean delay to 27.29 hours. Removing UQS preserved all 7 attacks, with all 7 in Action and 3 false-alarm events routed to Review. These results show that PCS and ERS contributed to the tested full configuration, whereas UQS provided no demonstrated operational benefit in this benchmark. These conclusions are specific to this dataset and ablation setup; they do not establish universal importance or irrelevance of the signals.

**Evidence:** `results/core_triage_experiment.md`, Section 4.

## 3. Hydraulic Risk Validation

For 34 converged assets with complete observations, ISS was associated with affected customer nodes within the same hydraulic outage simulations (Spearman rho = 0.6805, p = 9.49e-6). Base Risk was also associated with affected nodes (rho = 0.5805, p = 3.20e-4), but this is not independent validation because ISS contributes to Base Risk and both quantities arise from the same simulation. After linear adjustment of Base Risk for ISS, the residual association with affected nodes was not statistically significant (rho = -0.0632, p = 0.7224). Structural Criticality versus ISS (rho = 0.0932, p = 0.6001) and simulation-free MDCI versus ISS (rho = 0.1300, p = 0.4638) were also not statistically significant. The current evidence therefore supports ISS as the consequence-related signal measured in this simulation; it does not establish independent predictive validity for the composite risk score.

**Evidence:** `results/risk_assets_report.csv`; `risk/hydraulic_simulation.py`.

## 4. Synthetic WNTR Stress Test

The 336-hour WNTR C-Town evaluation contains 240 hours of normal background and 96 hours across four synthetic scenarios. All five policies preserved all four scenario events across Action and Review. However, Policy 3 placed 3/4 attacks in Action and 1 in Review, Policy 4 placed 3/4 in Action and 1 in Review, and Policy 5 placed all 4/4 in Action. Compared with persistence (4 Action false-alarm events), confidence-only gating and trust-plus-risk gating each produced 3 Action false-alarm events; full trust gating produced 4. The experiment is a synthetic stress test using simulated telemetry, not an independent real-world benchmark. It provides limited evidence about policy behaviour under the simulated conditions and should not be presented as independent validation of real attack detection.

**Evidence:** `results/wntr_benchmark_report.md`; `results/tables/table6_wntr_benchmark.md`.

---

## Interpretation and Limitations

- Detector-level attack detection and triage-level routing are different outcomes. A detected attack may be assigned to Review rather than Action.
- The official BATADAL test set contains only three baseline false-alarm events; avoid broad claims based on this small count.
- The risk residual result is a Spearman association between residuals after linear adjustment, not a formal partial Spearman correlation.
- The WNTR evaluation uses synthetic simulated telemetry and should not be described as an independent real-world benchmark.
- Findings should be updated when the corresponding experiment outputs are regenerated.
- **ERS implementation:** Both the calibration and triage cross-validation experiment paths call `compute_ers()` without the optional `z_scores` argument. They therefore use the attribution path (`compute_sensor_attributions`) and evaluate sensor-ranking stability using top-k Jaccard overlap and Spearman rank correlation under Gaussian input perturbations. Although the input arrays contain standardized sensor scores, they are not passed through the separate direct z-score branch. The estimator attempts `shap.LinearExplainer` and falls back to the corresponding Ridge model if SHAP initialization fails. A diagnostic of the current Windows environment found 36 Ridge fallbacks and no SHAP explainers. The explainer types used during the original archived experiment runs were not recorded, so their historical runtime mode cannot be established from the available evidence.

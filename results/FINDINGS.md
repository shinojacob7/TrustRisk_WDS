# TrustRisk-WDS — Experimental Findings

This document records the current experimental evidence and implementation updates. Dataset 04 cross-validation, official BATADAL test evaluation, hydraulic risk analysis, and WNTR-simulated evaluation are reported separately because they use different evaluation settings.

## 1. Trust Routing and False-Alarm Reduction

### Dataset 04 Cross-Validation

The updated leave-one-attack-event-out cross-validation evaluates all five labelled attack events. The pre-committed selection objective requires all five attacks to reach the Action tier, then minimizes Action false-alarm hours, followed by mean alert delay.

The selected three-term trust configuration is:

- PCS weight: 0.40
- UQS weight: 0.50
- ERS weight: 0.10
- Action threshold: TS >= 0.70
- Review interval: 0.50 <= TS < 0.70

The selected Policy 4 configuration preserved all 5/5 attacks in Action, with 10 Action false-alarm hours and a mean alert delay of 16.0 hours. Candidate-specific values in the parameter-sweep CSV are not treated as persistence-baseline results.

The separate Policy 3 confidence-only cutoff comparison reports 5/5 attacks in Action at all evaluated cutoffs. At PCS >= 0.90, it records 32 Action false-alarm hours and a mean delay of 9.4 hours. These figures are reported separately from the selected Policy 4 configuration.

**Evidence:** `results/v3/triage_cv_report.md`; `results/v3/triage_cv_report.json`; `results/manifests/triage_cv.json`.

### Official BATADAL Test Set

The official BATADAL test evaluation contains 2,089 hours and seven ground-truth attacks. Under the updated operational definition, an Action false-alarm hour is an unnecessary false-alarm response reaching the immediate-action tier.

- Persistence (Policy 2): 10 Action false-alarm hours; 7/7 attacks in Action; mean delay 4.86 hours.
- Confidence-only gating (Policy 3): 0 Action false-alarm hours; 7/7 attacks in Action; mean delay 6.57 hours.
- Full trust gating (Policy 4): 0 Action false-alarm hours; 3/7 attacks in Action and 2/7 in Review (2 attacks lost); mean delay 19.43 hours.
- Trust plus risk gating (Policy 5): 0 Action false-alarm hours; 1/7 attacks in Action and 4/7 in Review (2 attacks lost); mean delay 15.86 hours.

Policy 3 preserves all seven attacks in Action; the frozen trust policy (Policy 4) preserves 5 of 7 attacks (3 in Action, 2 in Review, 2 lost), and Policy 5 preserves 5 of 7 attacks (1 in Action, 4 in Review, 2 lost). Policy 3 reduces Action false-alarm hours from 10 to zero while retaining all seven attacks in Action. Policies 4 and 5 also produce zero Action false-alarm hours, but lose two attacks each relative to confidence-only gating (with 5 validation events, a 3-weight-plus-cutoff search overfits). Therefore, the full trust policies do not demonstrate an additional Action false-alarm-hour reduction over confidence-only gating on this test set.

The official test set contains a small number of false-alarm events. Conclusions should remain specific to this benchmark and its operational definitions.

**Evidence:** `results/core_triage_experiment.md`; `results/core_triage_experiment.json`; `results/manifests/triage_test.json`.

## 2. Trust Signal Ablation & Attribution Concentration (ACS)

### Cross-Validation 5-Row Signal Ablation & Per-Signal Separability (Dataset 04, Fold-Isolated ERS)

Using independent per-variant weight and cutoff re-selection under the pre-registered CV rule (5/5 attacks in Action $\to$ min Action FA hours $\to$ min delay):

- **Full Trust (`PCS+UQS+ERS`, 0.4/0.5/0.1, TS $\ge$ 0.70)**: 5/5 in Action, **10 Action FA hours** (10 events), 16.0h mean delay.
- **Without UQS (`PCS+ERS`, 0.5/0.0/0.5, TS $\ge$ 0.95)**: 5/5 in Action, **24 Action FA hours** (15 events), 9.4h mean delay.
- **Without ERS (`PCS+UQS`, 0.4/0.6/0.0, TS $\ge$ 0.65)**: 5/5 in Action, **10 Action FA hours** (10 events), 16.0h mean delay (ERS adds no CV reduction beyond PCS+UQS).
- **PCS Only (`1.0/0.0/0.0`, PCS $\ge$ 0.95)**: 5/5 in Action, **27 Action FA hours** (18 events), 9.4h mean delay.
- **With ACS (`PCS+UQS+ERS+ACS`, 0.2/0.2/0.3/0.3, TS $\ge$ 0.70)**: 5/5 in Action, **8 Action FA hours** (8 events), 15.2h mean delay.

On pooled CV persistence alarm hours ($N=245$), per-signal AUROC (moving-block bootstrap 95% CI) and partial Spearman $\rho$ controlling for PCS are:

- **PCS**: AUROC **0.7723** [0.6618, 0.8607].
- **UQS**: AUROC **0.6403** [0.5605, 0.7179], partial $\rho = 0.0478$ ($p = 0.456$, not significant beyond PCS).
- **ERS**: AUROC **0.7293** [0.6460, 0.8216], partial $\rho = 0.1473$ ($p = 0.021$).
- **ACS**: AUROC **0.7502** [0.6143, 0.8531], partial $\rho = \mathbf{0.3997}$ ($p < 0.0001$).

**Conclusion on signals**: On Dataset 04 CV, **ACS** provides the strongest independent signal beyond PCS and reduces Action FA hours from 10 to 8 with 5/5 attacks in Action (retained as a CV-validated candidate 4th signal without re-opening the quarantined test set). On the frozen official test set (`0.40/0.50/0.10`), the test-set ablation confirms UQS showed no demonstrated operational benefit over PCS alone.

**Evidence:** `results/tables/trust_ablation.md`; `results/tables/signal_auroc.md`; `results/v3/trust_signal_ablation.json`; `results/core_triage_experiment.md`.

## 3. ERS Cross-Validation Fold Isolation

The cross-validation implementation was updated so that ERS receives the detector checkpoint fitted within the corresponding training fold rather than falling back to the globally frozen detector checkpoint.

`ResidualDetector.to_checkpoint()` exports the fold-specific detector parameters. `run_triage_cv.py` passes this checkpoint to `ExplanationReliabilityEstimator` when computing ERS.

The regression tests in `tests/test_ers_fold_isolation.py` check the checkpoint structure, confirm that ERS stores the supplied checkpoint, and guard against calling ERS with a bare constructor in the CV script.

The recorded CV run at commit `6097d67a2489e91d3fef8fd63a69f75b27459595` contains the fold-specific call:
`ExplanationReliabilityEstimator(checkpoint=det.to_checkpoint()).compute_ers(Z)`.

This confirms that the inspected recorded commit contains the fold-isolation implementation. The manifest records the run date, commit, configuration checksum, seed 42, and command. It does not independently prove every aspect of the historical runtime environment.

**Evidence:** `experiments/v3_residual/common.py`; `experiments/run_triage_cv.py`; `tests/test_ers_fold_isolation.py`; `results/manifests/triage_cv.json`.

## 4. Hydraulic Risk Validation

The hydraulic analysis evaluates simulated component outages across pumps, valves, tanks, and monitored junction manifolds. The validation sample contains 34 converged assets with complete observations.

The principal associations are:

- ISS versus affected customer nodes: Spearman rho = 0.6805, p = 9.49e-6.
- Raw Base Risk versus affected nodes: rho = 0.5805, p = 3.20e-4.
- Partial Spearman correlation of Base Risk with affected nodes controlling for ISS: **rho = 0.2841, p = 0.1092** (n = 34; not statistically significant).
- Structural Criticality versus ISS: rho = 0.0932, p = 0.6001.
- MDCI versus ISS: rho = 0.1300, p = 0.4638.
- Base Risk versus ISS: rho = 0.6109, p = 1.24e-4.
- Mean Kendall rank correlation across 1,000 sensitivity draws: tau = 0.9859.

The raw Base Risk association with affected nodes is not independent validation because ISS contributes to Base Risk and both measures arise from the same hydraulic outage simulations. The Base Risk-versus-ISS association also compares the composite score with one of its own components.

The partial Spearman correlation controlling for ISS (rho = 0.2841, p = 0.1092) shows that the composite Base Risk adds no statistically significant consequence information beyond simulated hydraulic impact (ISS) alone. (Residualising Base Risk linearly on ISS alone similarly yields no significant association.)

The sensitivity analysis indicates stable rankings under the evaluated perturbations. Ranking stability does not establish independent predictive validity or real-world protection effectiveness. Independent validation using another hydraulic scenario, dataset, or external customer-impact observations remains necessary.

**Evidence:** `results/risk_validation.md`; `results/risk_assets_report.csv`; `risk/hydraulic_simulation.py`.

## 5. Synthetic WNTR C-Town Stress-Test Evaluation

The 14-day WNTR simulation of C-Town (`CTOWN.INP`) contains 336 hours: 240 hours of normal operational background and 96 hours across four author-generated demand-surge scenarios (`J280`, `J422`, `J300`, `J269`), evaluated with the BATADAL-trained frozen detector and the project's trust engine (`trust_frozen_config.json`, not re-fitted on WNTR telemetry).

The report records:

- Raw detector threshold (Policy 1): 4 Action / 0 Review / 0 Lost; 34 Action FA hours (12 events); 0.00h mean delay.
- Persistence (Policy 2): 4 Action / 0 Review / 0 Lost; 37 Action FA hours (4 events); 1.50h mean delay.
- Confidence-only gating (Policy 3, PCS >= 0.90): 3 Action / 1 Review / 0 Lost; 14 Action FA hours (3 events); 1.67h mean delay.
- Full trust gating (Policy 4, Frozen ATI): 0 Action / 2 Review / 2 Lost; 0 Action FA hours (0 events).
- Policy 5 was omitted because a validated C-Town physical-risk mapping is unavailable.

Policy 3 preserves all 4/4 scenarios while cutting Action FA hours from 37 to 14; Policy 4 reaches 0 Action FA hours but suppresses 2 of 4 out-of-distribution WNTR scenarios below the review threshold due to UQS saturation. This is a synthetic stress test of transfer to differently simulated telemetry and is not independent real-world validation.

**Evidence:** `results/wntr_benchmark_report.md`; `results/tables/wntr_stress.md`; `results/manifests/wntr_stress.json`.

## 6. Overall Summary & Limitations

- **Detector**: Unchanged; pointwise F1 = 0.8368, all 7 test attacks detected.
- **Cross-validation**: With all 5 attacks reaching Action, the full trust score cuts Action FA hours from 27 (PCS only) to 10; adding ACS gives 8. UQS adds nothing beyond PCS (partial rho = 0.0478, p = 0.456); ACS adds the most (partial rho = 0.3997, p < 0.001). *(Note: Policy 3 CV grid stopped at 0.90, at the grid edge; Policy 5 fast-path thresholds 0.80/0.35 and 0.75/0.55 were carried over from the prior scale.)*
- **Test set**: Confidence gating (Policy 3) is best: 0 Action FA hours with all 7 attacks in Action. The CV-selected trust policy (Policy 4) also reaches 0 Action FA hours but preserves only 5 of 7 attacks (3 in Action, 2 in Review, 2 lost). With only 5 validation events, a 3-weight-plus-cutoff search overfits.
- **Risk**: Simulated hydraulic impact (ISS, rho = 0.6805 with affected nodes) carries the consequence signal; composite Base Risk adds no significant information beyond ISS (partial rho = 0.2841, p = 0.1092).

## 7. Interpretation and Limitations

- Detector-level attack detection and triage-level routing are different outcomes. An attack can be preserved in the Review tier without reaching immediate Action.
- Action false-alarm hours and Action false-alarm event counts are different measures and must not be interchanged.
- Cross-validation, official BATADAL test evaluation, hydraulic outage simulation, and WNTR synthetic evaluation have different scopes and must be reported separately.
- The official BATADAL test set contains seven attacks and a small number of false-alarm events. Avoid broad generalizations from this sample.
- The hydraulic risk analysis does not establish independent predictive validity for the composite Base Risk score.
- The WNTR evaluation uses simulated telemetry and is not an independent real-world benchmark.
- ERS fold isolation is implemented and covered by targeted regression tests. Historical experiment provenance should be described only to the extent supported by the recorded manifest and source revision.
- Findings should be updated when the corresponding experiment outputs are regenerated.

## 7. Task Completion Notes

### Task 3.1 and Task 3.2 — False-Alarm Hours and Selection Rule

The selection rule was revised to require all validation attacks to reach Action before minimizing Action false-alarm hours and then mean delay. The search grid and reporting were updated accordingly. The selected Policy 4 configuration is PCS 0.40, UQS 0.50, ERS 0.10, with an Action threshold of 0.70.

### Task 3.7 — Script-Generated Tables

The experiment tables are generated by scripts into `results/tables/`, with CSV and LaTeX outputs and run manifests under `results/manifests/`. The manifests record available run metadata; they should not be interpreted as proving provenance that was not captured at experiment time.


## 8. Policy 5 Threshold Provenance
Policy 5 routing thresholds (standard_action_ts=0.80, standard_action_r_phys=0.35, fast_path_ts=0.75, fast_path_r_phys=0.55) were carried over from the October validation and were not re-selected for the updated trust weights (Status Report 3 item 4.4).

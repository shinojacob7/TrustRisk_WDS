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
- Full trust gating (Policy 4): 0 Action false-alarm hours; 3/7 attacks in Action and 4/7 in Review; mean delay 10.14 hours.
- Trust plus risk gating (Policy 5): 0 Action false-alarm hours; 2/7 attacks in Action and 5/7 in Review; mean delay 6.86 hours.

All seven attacks are preserved across Action and Review under all five policies. Policy 3 reduces Action false-alarm hours from 10 to zero while retaining all seven attacks in Action. Policies 4 and 5 also produce zero Action false-alarm hours, but move more attacks from Action into Review. Therefore, the full trust policies do not demonstrate an additional Action false-alarm-hour reduction over confidence-only gating on this test set.

The official test set contains a small number of false-alarm events. Conclusions should remain specific to this benchmark and its operational definitions.

**Evidence:** `results/core_triage_experiment.md`; `results/core_triage_experiment.json`; `results/manifests/triage_test.json`.

## 2. Trust Signal Ablation

The updated official test-set ablation reports:

- Full three-term trust configuration: 7/7 attacks preserved, 3 in Action, 0 Action false-alarm hours, and 10.14-hour mean delay.
- Ablating PCS: 5/7 attacks preserved, 1 Action false-alarm hour, and 29.43-hour mean delay.
- Ablating UQS: 7/7 attacks preserved, all 7 in Action, 0 Action false-alarm hours, and 6.57-hour mean delay.
- Ablating ERS: 3/7 attacks preserved, 0 Action false-alarm hours, and 33.86-hour mean delay.

These results indicate that PCS and ERS affected attack preservation in the evaluated ablation configuration. UQS showed no demonstrated operational benefit in this test-set ablation. The findings are configuration- and dataset-specific; they do not establish universal importance or irrelevance of any trust signal.

**Evidence:** `results/core_triage_experiment.md`, Section 4; `results/tables/table5c_component_ablation.md`.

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
- Base Risk residuals after linear adjustment for ISS versus affected nodes: rho = -0.0632, p = 0.7224.
- Structural Criticality versus ISS: rho = 0.0932, p = 0.6001.
- MDCI versus ISS: rho = 0.1300, p = 0.4638.
- Base Risk versus ISS: rho = 0.6109, p = 1.24e-4.
- Mean Kendall rank correlation across 1,000 sensitivity draws: tau = 0.9859.

The raw Base Risk association with affected nodes is not independent validation because ISS contributes to Base Risk and both measures arise from the same hydraulic outage simulations. The Base Risk-versus-ISS association also compares the composite score with one of its own components.

The residual result is a Spearman association between Base Risk residuals after linear regression on ISS and affected nodes. It is not a formal partial Spearman correlation. It does not show a statistically significant residual association.

The sensitivity analysis indicates stable rankings under the evaluated perturbations. Ranking stability does not establish independent predictive validity or real-world protection effectiveness. Independent validation using another hydraulic scenario, dataset, or external customer-impact observations remains necessary.

**Evidence:** `results/risk_validation.md`; `results/risk_assets_report.csv`; `risk/hydraulic_simulation.py`.

## 5. WNTR-Simulated C-Town Evaluation

The extended-period WNTR evaluation contains 336 hours: 240 hours of normal operational background and 96 hours across four synthetic cyber-physical attack scenarios.

The report records:

- Raw detector threshold: 4/4 attacks preserved; 12 Action false-alarm events.
- Persistence: 4/4 attacks preserved; 4 Action false-alarm events.
- Confidence-only gating: 4/4 attacks preserved across Action and Review; 3 Action false-alarm events; 1.5-hour mean delay.
- Full trust gating: 4/4 attacks preserved across Action and Review; 4 Action false-alarm events; 1.5-hour mean delay.
- Trust plus risk gating: 4/4 attacks preserved across Action and Review; 3 Action false-alarm events; 1.5-hour mean delay.

Policies 3 and 5 reduce Action false-alarm events from four under persistence to three, a 25% reduction. Policy 4 records four Action false-alarm events and does not reduce that count.

This is a synthetic evaluation using WNTR-simulated telemetry. It is not independent real-world validation. The results provide evidence about policy behaviour under the simulated conditions only.

**Evidence:** `results/wntr_benchmark_report.md`; `results/wntr_benchmark_report.json`; `results/manifests/wntr_stress.json`.

## 6. Interpretation and Limitations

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

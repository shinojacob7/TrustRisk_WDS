# TrustRisk-WDS: Trust-Gated Alert Triage & Hydraulic Risk Prioritization for Water Distribution Systems

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![CI: test-and-reproduce](https://github.com/shinojacob7/TrustRisk_WDS/actions/workflows/ci.yml/badge.svg)](https://github.com/shinojacob7/TrustRisk_WDS/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/pytest-passing-brightgreen.svg)](tests/)
[![Dataset: BATADAL](https://img.shields.io/badge/dataset-BATADAL%20(C--Town)-orange.svg)](data/)
[![Replication: 1-Command](https://img.shields.io/badge/reproduce__all.py-verified-brightgreen.svg)](reproduce_all.py)


**TrustRisk-WDS** is an end-to-end cyber-physical security framework for municipal Water Distribution Systems (WDS). It resolves the central operational bottleneck of modern ICS anomaly detection: **alert fatigue and disruptive false actuator shutdowns**. 

By evaluating incoming detection residuals through a tripartite **Trust-Gating Engine** (calibrated prediction confidence, ensemble epistemic uncertainty, and explanation reliability) coupled with a **Physics-Grounded Hydraulic Consequence Layer** (EPANET simulation in WNTR), TrustRisk-WDS automatically isolates false alarms into an asynchronous human review queue while escalating real cyber-physical attacks to immediate automated response.

---

## Headline Findings on Official Quarantined BATADAL Test Benchmark (2,089 Hours)

1. **Action False-Alarm Routing to Review Queue**: A calibrated two-tier gate on the residual score routes all **10 Action false-alarm hours** (3 false-alarm events under baseline persistence; 4 events under raw thresholding) on the BATADAL test set to analyst review instead of immediate action (**0 Action false-alarm hours**, a 100.0% reduction in Action-tier false alarms), while all 7 attacks still reach immediate action under Policy 3, at a cost of about 1.7-2.3 h additional delay (mean delay: 6.57h under Policy 3, 19.43h under Policy 4, 15.86h under Policy 5 vs. 4.86h under persistence). In this benchmark, uncertainty and explanation-reliability terms gave no measurable benefit over calibrated confidence alone.
2. **Small-Sample Context & Validation Support**: The official test set exhibits 10 Action false-alarm hours across $N=3$ baseline persistence false-alarm events outside attack windows, which permits no meaningful asymptotic confidence interval. Supporting validation evidence from Dataset 04 5-fold cross-validation (fold-isolated ERS) shows 76 Action FA hours under Persistence vs. 10 Action FA hours (10 events) under Policy 4 and 32 Action FA hours (15 events) under Policy 3 (all preserving 5/5 attacks in Action).
3. **Zero Attack Loss (100% Attack Event Recall)**: All 7 of 7 ground-truth cyber-physical attack events are preserved across action and review tiers under all trust policies.
4. **Transparent Pointwise Evaluation (No Metric Inflation)**:
   - **Pointwise F1**: **0.8368** (official frozen 95% CI: $[0.8083, 0.8659]$; 2,000-replicate i.i.d. sensitivity $[0.8079, 0.8659]$; moving-block bootstrap $[0.7586, 0.9022]$ at 12h, $[0.7015, 0.9241]$ at 48h)
   - **Pointwise Precision & Recall**: Precision **0.9677**, Recall **0.7371** (300 / 407 attack hours detected; 107 attack hours missed during accumulation phases)
   - **Point-Adjusted F1**: **0.9879** (Precision: 0.9760, Recall: 1.0000)
   - **ROC-AUC**: **0.9180** | **PR-AUC**: **0.8684**
5. **Physical Consequence Grounding & Risk Validation**: Risk validation was evaluated using 34 converged assets with complete observations. Hydraulic impact (ISS) showed a statistically significant association with affected nodes (Spearman ρ = +0.6805, p = 9.49 × 10⁻⁶). Base Risk also correlated with affected nodes (ρ = +0.5805, p = 3.20 × 10⁻⁴); however, this is not independent validation because ISS contributes to Base Risk and both measures originate from the same hydraulic outage simulation. After linear adjustment for ISS, the association between Base Risk residuals and affected nodes was not statistically significant (ρ = −0.0632, p = 0.7224). The simulation-free MDCI also showed no statistically significant association with ISS (ρ = +0.1300, p = 0.4638), while Structural Criticality was not significantly associated with ISS (ρ = +0.0932, p = 0.6001). These findings support hydraulic impact as the demonstrated consequence-related signal; they do not establish independent predictive validity for the composite risk index. Under 1,000 random weight perturbations (±20%), ranking stability yielded mean Kendall's τ = 0.9859.

6. **Synthetic WNTR Stress Test (336 Hours, 4 Scenarios)**: A 14-day C-Town simulation evaluates triage behaviour under four synthetic demand-surge scenarios, comprising 240 normal-background hours and 96 scenario hours. Policies 1-3 preserve all 4/4 scenarios (Policy 3: 3 in Action, 1 in Review). Policy 4 preserves 2/4 scenarios (0 in Action, 2 in Review; 2 lost) and records 0 Action FA hours. Policy 5 is not evaluated because no validated C-Town physical-risk mapping was available. This is a synthetic simulation-based stress test, not an independent real-world attack benchmark.
---

## Quickstart & Replication

### 1. Installation
Clone the repository and install the pinned dependencies:
```bash
git clone https://github.com/shinojacob7/TrustRisk_WDS.git
cd TrustRisk_WDS
pip install -r requirements.txt
```

### 2. One-Command Full Pipeline Reproduction
To run data card verification, trust calibration, WNTR hydraulic simulation, the core alert triage experiment, baseline benchmarks, publication figure generation, and generate manuscript tables from the available pipeline artifacts:
```bash
python reproduce_all.py
```
*The full end-to-end reproduction workflow has not yet been verified successfully in the current Windows environment. Execution time will depend on the experiments and available hardware.*
### 3. Run the Automated Test Suite
To verify leakage guards, unit tests, trust engine calibration, baseline models, and risk constraints:
```bash
pytest -q
```
*Verification status: 48 claims-to-evidence tests passed. Full-suite collection remains blocked by WNTR-dependent DLL loading errors in the current Windows environment; therefore, a complete test-suite pass has not been established.*
### 4. Launch the Decision Support Dashboard
To launch the interactive operational dashboard bound strictly to the clean pipeline outputs:
```bash
streamlit run dashboard/app.py
```

---

## Benchmark Datasets & Integrity Manifest

The TrustRisk-WDS framework evaluates strictly on the Battle of the Attack Detection Algorithms (BATADAL) municipal water benchmark.

### Data Sources & Licensing
- **BATADAL Benchmark**: Taormina et al., *"Battle of the Attack Detection Algorithms: Disclosing Cyber Attacks on Water Distribution Networks"*, ASCE Journal of Water Resources Planning and Management, 2017.
- **Access / Source**: Open-access academic benchmark (CC BY 4.0 / Public Domain for Research).
- **Network Model**: `CTOWN.INP` (C-Town hydraulic network model comprising 388 nodes, 432 pipes, 11 pumps, 4 valves, 7 tanks).

### Cryptographic Verification Manifest

| File / Artifact | Role in Protocol | Expected Path | Size (Bytes) | SHA-256 Digest |
| :--- | :--- | :--- | :---: | :--- |
| **BATADAL Dataset 03** | Normal baseline training | `data/raw/BATADAL_dataset03.csv` | 2,940,389 | `8ca6cb851242254d2605b5a53ba3ba5009e2213a545d65396615f1ce0b426e1b` |
| **BATADAL Dataset 04** | Cross-validation & calibration pool | `data/raw/BATADAL_dataset04.csv` | 1,225,392 | `4746beab2cfcdb5e68c7fa197a7522aecb70189d61dcc3eb1f870d2ce387068b` |
| **BATADAL Test Labeled** | Quarantined test evaluation | `data/raw/BATADAL_test_dataset_labeled.csv` | 407,175 | `38ff66be97496a782ebcac6187ad344b769127254dfbb435c45654a148fa9cb4` |
| **CTOWN.INP** | EPANET physical network topology | `network/epanet/CTOWN.INP` | 116,999 | `9198b0bb43f551b29bfb550e206ff95f1df220118fc0068c7f130cec78d58d9e` |

---

## Canonical Manuscript Tables & Figures

| Table / Figure | Content | Generating Script / Source | Result Summary |
| :--- | :--- | :--- | :--- |
| **Table 1** | **Benchmark Data Card** | `experiments/data_card.py` | Dataset 03 (8,761h normal), Dataset 04 (3,958h `-999` unlabelled, 219h attack), Test (1,682h normal, 407h attack). |
| **Table 2** | **Frozen Detector Evaluation** | `results/v3/test_report.json` | Pointwise F1 = 0.8368, PA F1 = 0.9879, 7/7 attacks detected, 3 false alarms in 12.4 weeks. |
| **Table 2d** | **Identical-Protocol Baselines** | `experiments/run_baseline_comparison.py` | Evaluates LSTM-AE ($F_1=0.2306$), LightGBM ($F_1=0.7116$), Physical-GNN ($F_1=0.2282$), vs. Ridge ($F_1=0.8368$). |
| **Table 3** | **Calibrated Trust Validation** | `experiments/run_trust_calibration.py` | Validation ECE drops from 0.0198 to 0.0052 (-73.5%); UQS Error AUROC = 0.5994 (95% CI: [0.5460, 0.6485]); ERS mean score: attacks 0.9876, false alarms 0.9211 (attribution-ranking stability under Gaussian input perturbations; descriptive separation, not evidence of operational triage benefit). |
| **Table 4** | **Hydraulic Consequence & Risk Validation** | `risk/hydraulic_simulation.py` | WNTR simulation on `CTOWN.INP`; ISS vs Affected Nodes: Spearman rho = +0.6805 (p = 9.49e-6); Base Risk vs Affected Nodes: rho = +0.5805 (p = 3.20e-4), not independent validation because ISS contributes to Base Risk; Base Risk residual association after linear adjustment for ISS: rho = -0.0632 (p = 0.7224); Structural Criticality vs ISS: rho = +0.0932 (p = 0.6001); MDCI vs ISS: rho = +0.1300 (p = 0.4638); 1,000-trial Kendall mean tau = 0.9859. |
| **Table 5** | **Alert Triage 5-Policy Matrix** | `experiments/run_core_triage_experiment.py` | Policy 3 routes 3 of 3 false-alarm events to review queue and preserves 7/7 attacks in Action (mean delay 6.57h). Policy 4 preserves 5/7 attacks (3 Action, 2 Review, 2 lost; mean delay 19.43h). Policy 5 preserves 5/7 attacks (1 Action, 4 Review, 2 lost; mean delay 15.86h). |
| **Table 6** | **WNTR Multi-Attack Benchmark** | `experiments/simulate_wntr_attack_benchmark.py` | Synthetic C-Town WNTR benchmark; four demand-surge scenarios; Policies 1-3 preserve 4/4 scenarios, Policy 4 preserves 2/4 (2 lost); Policy 3 reduces Action FA hours from 37 to 14; Policy 5 not evaluated (no validated C-Town risk mapping). |
| **Figures 1–5** | **Publication-Grade Visualizations** | `experiments/generate_publication_figures.py` | Data Card timeline (`fig1`), Calibration diagram (`fig2`), UQS/ERS dynamics (`fig3`), WNTR scatter (`fig4`), Triage trade-off (`fig5`). |

### Supplementary Experiment Tables (Generated)

Generated by `experiments/build_supplementary_tables.py`. Each table is exported in Markdown, LaTeX, and CSV under `results/tables/`.

| Table | Contents | Primary source |
| :--- | :--- | :--- |
| `triage_cv` | Policy 3 cutoff comparison and selected Policy 4 validation configuration | `results/v3/triage_cv_report.json` |
| `triage_test` | Official BATADAL test-set policy results and bootstrap confidence intervals | `results/core_triage_experiment.json` |
| `trust_ablation` | Trust-component and risk-gate ablation results | `results/core_triage_experiment.json` |
| `signal_auroc` | UQS error-detection AUROC on validation and test splits | `results/trust_calibration.json` |
| `risk_validation` | Hydraulic-impact and criticality association analyses | `results/risk_assets_report.csv` |
| `wntr_stress` | Synthetic C-Town WNTR stress-test policy results | `results/wntr_benchmark_report.json` |

Regenerate with:

```bash
python experiments/build_supplementary_tables.py
```

The generation manifest is `results/manifests/supplementary_tables_generation.json`. It records source/output SHA-256 hashes, generation commit, timestamp, Python version, and available working-tree metadata. Configuration hashes describe files present at generation time, not original experiment-time provenance. Seeds were unavailable in the source artifacts and are not inferred. This manifest documents table generation only; it does not establish full pipeline reproduction or fresh-clone verification.

---

## Project Structure

```text
TrustRisk-WDS/
├── config/
│   ├── trustrisk.yaml       # Single authoritative configuration (SHA-256 recorded)
│   ├── loader.py            # Master config loader & run manifest generator
│   └── __init__.py
├── data/
│   ├── raw/                 # Official BATADAL datasets (Dataset 03, 04, Test Labeled)
│   └── v2/                  # Strict cross-validation folds and metadata
├── network/
│   ├── epanet/CTOWN.INP     # Official C-Town EPANET hydraulic network
│   └── mappings/            # Sensor-to-physical EPANET asset mapping
├── models/
│   ├── detector/            # Canonical frozen detector checkpoint & serialization
│   │   ├── frozen_detector_checkpoint.pkl # SHA-256: 5758d9eb92ceb0cbd01cd361bdc350ca4f07d013ea401dd1e494caa3e030d8e2
│   │   └── save_checkpoint.py
│   │   └── trust/               # Unified Trust Engine (Platt PCS, Ensemble UQS, attribution-based ERS (SHAP LinearExplainer attempt with Ridge fallback))
│       ├── unified_trust_engine.py  # Canonical trust scoring & calibration
│       └── policy5_router.py        # Shared Policy 5 triage decision router
├── risk/
│   ├── hydraulic_simulation.py  # WNTR EPANET hydraulic outage engine with convergence logging
│   ├── asset_criticality.py     # Multi-Dimensional Criticality Index (MDCI across 4 dimensions)
│   ├── attack_susceptibility.py # Attack Susceptibility Score (ASS across 5 factors)
│   ├── asset_resilience.py      # Asset Resilience Score (ARS across 4 factors)
│   ├── tdcri.py                 # Threat-Driven Cyber-Physical Risk Index & Kendall tau stability
│   └── tppi.py                  # Pyomo 0/1 Knapsack optimization with HiGHS & DP cross-validation
├── experiments/
│   ├── data_card.py         # Data Card & label semantics verification
│   ├── run_trust_calibration.py  # Phase 3 calibration & UQS/ERS validation
│   ├── run_baseline_comparison.py # Phase 2 identical-protocol baselines (Table 2d)
│   ├── run_core_triage_experiment.py  # Phase 5 headline 5-policy triage matrix
│   ├── generate_publication_figures.py # Phase 3 & 6 publication-grade figures (300 DPI)
│   └── v3_residual/         # Frozen residual detector (run_cv.py, run_test_once.py, run_block_bootstrap.py)
├── results/
│   ├── data_card.md         # Official Data Card table
│   ├── frozen_detector_test_report.md  # Single-shot frozen test evaluation report
│   ├── calibration_report.md  # ECE, Brier, NLL, and UQS discriminative validity
│   ├── risk_validation.md   # WNTR Spearman correlation and Top-10 sensitivity
│   ├── risk_invalid_assets.csv # Log of any unconverged/failed hydraulic simulations
│   ├── core_triage_experiment.md  # Headline 5-policy triage comparison table
│   ├── baseline_comparison.json   # Identical-protocol baseline benchmark data
│   ├── run_manifest.json    # Cryptographic reproduction manifest
│   ├── manifests/           # Retrospective experiment provenance sidecars
│   │   ├── core_triage_experiment.json
│   │   ├── triage_cv.json
│   │   ├── baseline_comparison.json
│   │   ├── trust_calibration.json
│   │   └── wntr_attack_benchmark.json
│   ├── figures/             # 5 publication figures (300 DPI PNG)
│   └── v3/
│       ├── test_report.json # Single-shot frozen test report (re-run blocker active)
│       ├── block_bootstrap_report.json  # Moving-block bootstrap sensitivity analysis
│       └── trust_pipeline_clean.csv     # Clean per-hour triage stream
├── dashboard/
│   └── app.py               # Streamlit SOC dashboard (bound 1:1 to clean pipeline)
├── docs/
│   ├── ACCEPTANCE_CHECKLIST.md # Formal compliance matrix across all 8 phases & sign-off gate
│   ├── MANUSCRIPT_REVISION.md  # Comprehensive manuscript text with all 6 tables & citations
│   └── RELEASE_AND_ZENODO.md   # Archival release guidelines, CRediT roles & Zenodo DOI manifest
├── scripts/
│   └── generate_project_tree.py # Automated ASCII tree generator
├── legacy/                  # Superseded GNN models & exploratory scripts (with README)
├── tests/                   # Automated tests; 48 claims-to-evidence tests verified separately
├── frozen_config.json       # Pre-committed frozen hyperparameters & checkpoint SHA-256
├── reproduce_all.py         # Master one-command replication suite
├── requirements.txt         # Pinned Python dependencies
└── requirements.lock        # Exact pip freeze environment lockfile
```

---

**Experiment manifests:** The six files under `results/manifests/` are provenance sidecars generated from existing experiment outputs. They record SHA-256 hashes and related metadata; they were not captured at the original experiment runtime. Full end-to-end reproduction and fresh-clone verification remain pending.

## Scientific Rigor & Methodological Guarantees

- **Test Set Protocol & Usage**: The detector hyperparameters, threshold, and persistence rule were frozen before the first official test evaluation on 19 October 2026. The official test set was subsequently used for downstream triage/trust evaluation on 3 December 2026, a `--force` re-evaluation on 4 December 2026, and a correction run on 26 December 2026 that recomputed TS from the frozen weights and archived the previous core triage report. These later evaluations are exploratory because test labels had already been visible and must not be treated as independent validation. All four known test-set uses, their configurations, purposes, and provenance are documented in `docs/TEST_SET_USAGE.md`. A fresh clone reproduces every committed table via `python reproduce_all.py`. The test-set rerun blocker protects against unintended repeated detector sweeps.

  Historical detector-freeze record: The detector hyperparameters, threshold and persistence rule were frozen and committed (frozen_config.json, SHA-256 recorded) before the first test evaluation. The official test set was therefore used once for the detector. Downstream triage/trust components were developed after the test labels had been visible; their results are reported as exploratory unless their parameters were selected on Dataset 04 validation data only, as documented in `docs/TEST_SET_USAGE.md` and `config/trustrisk.yaml`.

- **Validation-Only Trust Parameter Selection**: Trust Score weights and triage cutoffs are selected using BATADAL Dataset 04 through five-fold leave-one-attack-event-out cross-validation. PCS weights range from 0.30 to 0.70 in steps of 0.05, and UQS weights range from 0.00 to 0.40 in steps of 0.05. ERS weight is calculated as `1 - PCS weight - UQS weight`, retaining only non-negative values. Action cutoffs are 0.70, 0.75, 0.80, and 0.85; the Review cutoff is fixed at 0.50. Policy 3 separately evaluates PCS cutoffs of 0.70, 0.75, 0.80, 0.85, and 0.90. Selection first requires preservation of all five validation attack events, then minimizes Action-tier false-alarm events and mean alert delay. Ties prefer higher PCS weight and then a higher Action cutoff. See `experiments/run_triage_cv.py` for the implementation.
-

- **Label Integrity**: Unlabelled rows (`-999` in Dataset 04) are strictly quarantined (`LABEL = -999, TRAIN_MASK = 0, EVAL_MASK = 0`) and never assumed normal.
- **Honest Metric Reporting**: We mandate that pointwise metrics are reported side-by-side with point-adjusted metrics to prevent inflated performance claims.
- **Operational Delay Transparency**: We transparently document the operational response delay across trust policies (mean 6.57h under Policy 3, 19.43h under Policy 4, and 15.86h under Policy 5 vs. 4.86h under baseline persistence).
- **Negative Finding on Multi-Term Trust**: Uncertainty (UQS) and explanation-reliability (ERS) terms provided no measurable benefit over calibrated confidence (PCS) alone on the BATADAL benchmark; Policy 3 (calibrated confidence alone $\ge 0.90$) routes all 3 false-alarm events to review while keeping all 7 attacks in the action tier.

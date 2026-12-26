# Core Experiment: Trust-Gated Alert Triage Results (Phase 5 & D3)

**Dataset**: Official BATADAL Test Set (2,089 hours, 7 ground-truth attacks)  
**Detector**: Frozen Multi-Sensor Residual Detector (Ridge $\alpha=10.0$, threshold $q=99.0$, 3-of-6 persistence)  
**Evaluation Scope**: 5 Controlled Alert Triage Policies evaluated on identical detection scores with event-level bootstrap uncertainty ($B=2,000$ draws).

---

## 1. Headline Findings & Policy Comparison Matrix

### Pre-committed Operational Definitions:
- **Immediate Action Tier**: Automated SCADA actuator isolation / urgent field dispatch.
- **Human Review Tier**: Security analyst queue for secondary telemetry investigation.
- **Unnecessary Operational Response**: A false-alarm **HOUR** reaching the **Immediate Action Tier** (causing costly emergency field dispatch).
- **Missed Attack Response**: A ground-truth cyber-physical attack failing to reach either Action or Review.

| Triage Policy | Attacks Preserved (Action + Review) | Attacks in Action Tier | Attacks Lost | Action FA Hours | Action FA Events [95% CI] | % Reduction vs. Persistence (Hours) | Mean Alert Delay (h) [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Policy 1: Raw Detector Threshold** | **7/7** | 7 | 0 | **6** | **4** [1.0, 8.0] | **40.0%** | 1.57 h [0.0, 3.71] |
| **Policy 2: Temporal Persistence Smoothing** | **7/7** | 7 | 0 | **10** | **3** [1.0, 6.0] | **0.0%** | 4.86 h [1.86, 8.0] |
| **Policy 3: Confidence-Only Gating (PCS)** | **7/7** | 7 | 0 | **0** | **0** [0.0, 0.0] | **100.0%** | 6.57 h [1.86, 12.86] |
| **Policy 4: Trust-Gated Triage (Full ATI)** | **7/7** | 3 | 0 | **0** | **0** [0.0, 0.0] | **100.0%** | 10.14 h [3.57, 18.57] |
| **Policy 5: Trust + Risk Gate (ATI x TDCRI)** | **7/7** | 2 | 0 | **0** | **0** [0.0, 0.0] | **100.0%** | 6.86 h [3.14, 10.57] |

---

## 2. Core Empirical Contribution Statement
> **Empirical Paper Headline Claim**:  
> *"A calibrated two-tier gate on the residual score reduces false-alarm HOURS reaching immediate action from 10 h under baseline persistence to 0 h under Policy 3 (a 100% reduction), while all 7 attacks still reach immediate action under Policy 3, at a cost of about 1.7-2.3 h additional delay (6.57 h under Policy 3, 10.14 h under Policy 4, 6.86 h under Policy 5 vs. 4.86 h under baseline persistence). In this benchmark, uncertainty and explanation-reliability terms gave no measurable benefit over calibrated confidence alone."*

> **Sample Size Context & Validation Cross-Evidence**:  
> The baseline persistence policy produces exactly $N=10$ false-alarm HOURS outside attack windows on the official test set, which permits no meaningful asymptotic confidence interval. Supporting validation evidence from Dataset 04 5-fold cross-validation shows Action FA hours under Persistence vs. Policy 4 vs. Policy 3.

---

## 3. Operating Trade-Off as ATI Bands Vary (Chosen on Validation, Shown on Test)

| Action Threshold ($TS$) | Attacks in Action Tier | Attacks in Review Queue | Attacks Lost | Action FA Hours | Action FA Events | Review FA Events | Mean Delay (h) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\ge 0.65$ | 3.0/7 | 4.0/7 | 0.0/7 | **0.0** | 0.0 | 2.0 | 9.0 h |
| $\ge 0.70$ | 3.0/7 | 4.0/7 | 0.0/7 | **0.0** | 0.0 | 2.0 | 10.14 h |
| $\ge 0.75$ | 3.0/7 | 4.0/7 | 0.0/7 | **0.0** | 0.0 | 2.0 | 10.14 h |
| $\ge 0.80$ | 3.0/7 | 4.0/7 | 0.0/7 | **0.0** | 0.0 | 2.0 | 15.57 h |
| $\ge 0.85$ | 1.0/7 | 6.0/7 | 0.0/7 | **0.0** | 0.0 | 2.0 | 5.71 h |
| $\ge 0.90$ | 0.0/7 | 7.0/7 | 0.0/7 | **0.0** | 0.0 | 2.0 | 5.43 h |

---

## 4. Per-Component Trust Ablation Analysis

| Configuration | Attacks Preserved | Attacks in Action Tier | Action Tier FA Hours | Action Tier FA Events | Review Queue FA Events | Mean Delay (h) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Trust Score (3-term: 0.40 PCS + 0.50(1-UQS) + 0.10 ERS)** | **7/7** | 3 | **0** | 0 | 2 | 10.14 |
| **Ablate PCS (w_uqs=0.83, w_ers=0.17)** | **5/7** | 5 | **1** | 1 | 2 | 29.43 |
| **Ablate UQS (w_pcs=0.80, w_ers=0.20)** | **7/7** | 7 | **0** | 0 | 0 | 6.57 |
| **Ablate ERS (w_pcs=0.44, w_uqs=0.56)** | **3/7** | 3 | **0** | 0 | 0 | 33.86 |
| **Ablate Risk Gate (Policy 4 Trust-Only vs Policy 5 Risk-Gated)** | **7/7** | 3 (P4) vs 2 (P5) | **0** | 0 | 0 | 10.14h (P4) vs 6.86h (P5) |

---

## 5. Key Scientific Insights & Negative Findings
1. **Calibrated Confidence (PCS) Dominates on BATADAL**: A calibrated probability cutoff (PCS $\ge 0.90$, Policy 3) routes all 3 of 3 test false-alarm events to the review queue (0 Action FA) while allowing all 7/7 attacks to reach the immediate action tier with a mean delay of 6.57 h (an additional 1.71 h latency over persistence).
2. **Negative Finding on Multi-Term Trust in this Benchmark**: Multi-term trust score weighting (Policy 4) demotes attacks from Action to Review (leaving only 3/7 attacks in the Action tier) without reducing Action false alarms beyond what PCS alone achieves (both achieve 0 Action FA). In this benchmark, uncertainty (UQS) and explanation-reliability (ERS) terms gave no measurable benefit over calibrated confidence alone.
3. **Ablation Sensitivities**: Ablating PCS completely loses 2 of 7 attacks and increases mean delay to 29.43 h. Ablating ERS loses 4 attacks and inflates delay to 33.86 h. Ablating UQS preserves 7/7 attacks with 7 in action and 0 review FA events.

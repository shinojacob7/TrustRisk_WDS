# Dataset 04 Triage Cross-Validation Report (Task 3.1 & 3.2)

**Protocol**: Leave-One-Attack-Event-Out cross-validation across all 5 labelled attack events on Dataset 04.  
**Search Objective**: Pre-committed objective rule:
$$\text{Attacks in Action} = 5/5 \implies \min(\text{Action FA Hours}) \implies \min(\text{Mean Alert Delay})$$

---

## 1. Selected Pareto-Optimal Parameters
- **Trust Score Weights (3-term)**: $w_{\text{pcs}} = 0.40$, $w_{\text{uqs}} = 0.50$, $w_{\text{ers}} = 0.10$
- **Action Cutoff**: $TS \ge 0.70$ (Review queue: $0.50 \le TS < 0.70$)
- **Policy 3 PCS Cutoff**: $\text{PCS} \ge 0.90$
- **Validation Score**: Attacks in Action: **5.0/5**, Action FA Hours: **10.0**, Mean Delay: **16.0h**

---

## 2. Policy 3 Confidence-Only Cutoff CV Comparison
| policy   |   pcs_cutoff |   attacks_in_action |   attacks_in_review_only |   attacks_lost |   action_fa_hours |   action_fa_events |   review_fa_hours |   review_fa_events |   mean_delay_hours |
|:---------|-------------:|--------------------:|-------------------------:|---------------:|------------------:|-------------------:|------------------:|-------------------:|-------------------:|
| Policy 3 |         0.7  |                   5 |                        0 |              0 |                38 |                 13 |                38 |                 16 |                9.4 |
| Policy 3 |         0.75 |                   5 |                        0 |              0 |                35 |                 13 |                41 |                 17 |                9.4 |
| Policy 3 |         0.8  |                   5 |                        0 |              0 |                34 |                 13 |                42 |                 17 |                9.4 |
| Policy 3 |         0.85 |                   5 |                        0 |              0 |                34 |                 13 |                42 |                 17 |                9.4 |
| Policy 3 |         0.9  |                   5 |                        0 |              0 |                32 |                 15 |                44 |                 19 |                9.4 |

---

## 3. Top-10 Pareto Candidates (Policy 4 Trust-Gated Triage)
|   w_pcs |   w_uqs |   w_ers |   action_cutoff |   review_cutoff |   attacks_in_action |   attacks_in_review_only |   attacks_lost |   action_fa_hours |   action_fa_events |   review_fa_hours |   review_fa_events |   mean_delay_hours |   attacks_missing_action |
|--------:|--------:|--------:|----------------:|----------------:|--------------------:|-------------------------:|---------------:|------------------:|-------------------:|------------------:|-------------------:|-------------------:|-------------------------:|
|     0.4 |     0.5 |     0.1 |            0.7  |             0.5 |                   5 |                        0 |              0 |                10 |                 10 |                14 |                  7 |               16   |                        0 |
|     0.4 |     0.6 |     0   |            0.65 |             0.5 |                   5 |                        0 |              0 |                10 |                 10 |                 7 |                  6 |               16   |                        0 |
|     0.3 |     0.6 |     0.1 |            0.65 |             0.5 |                   5 |                        0 |              0 |                10 |                 10 |                13 |                 10 |               16   |                        0 |
|     0.3 |     0.5 |     0.2 |            0.7  |             0.5 |                   5 |                        0 |              0 |                10 |                 10 |                22 |                 11 |               17.2 |                        0 |
|     0.2 |     0.4 |     0.4 |            0.75 |             0.5 |                   5 |                        0 |              0 |                10 |                 10 |                51 |                 18 |               17.2 |                        0 |
|     0.6 |     0.4 |     0   |            0.75 |             0.5 |                   5 |                        0 |              0 |                11 |                 11 |                23 |                  7 |               16   |                        0 |
|     0.5 |     0.4 |     0.1 |            0.75 |             0.5 |                   5 |                        0 |              0 |                11 |                 11 |                23 |                  7 |               16   |                        0 |
|     0.5 |     0.5 |     0   |            0.7  |             0.5 |                   5 |                        0 |              0 |                11 |                 11 |                12 |                  5 |               16   |                        0 |
|     0.1 |     0.2 |     0.7 |            0.85 |             0.5 |                   5 |                        0 |              0 |                11 |                 11 |                65 |                 18 |               17.2 |                        0 |
|     0.3 |     0.7 |     0   |            0.6  |             0.5 |                   5 |                        0 |              0 |                12 |                 11 |                 7 |                  7 |               16   |                        0 |

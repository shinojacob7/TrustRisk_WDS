| Configuration | Attacks Preserved | Attacks in Action Tier | Action Tier False Alarms | Review Queue False Alarms | Mean Delay (h) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Full Trust Score (3-term: 0.40 PCS + 0.50(1-UQS) + 0.10 ERS)** | **5/7** | 3 | **0** | 0 | 19.43 h |
| **Ablate PCS (w_uqs=0.83, w_ers=0.17)** | **5/7** | 5 | **1** | 2 | 29.43 h |
| **Ablate UQS (w_pcs=0.80, w_ers=0.20)** | **7/7** | 7 | **0** | 0 | 6.57 h |
| **Ablate ERS (w_pcs=0.44, w_uqs=0.56)** | **3/7** | 3 | **0** | 0 | 33.86 h |
| **Ablate Risk Gate (Policy 4 Trust-Only vs Policy 5 Risk-Gated)** | **5/7** | 3 (P4) vs 1 (P5) | **0** | 0 | 19.43h (P4) vs 15.86h (P5) |

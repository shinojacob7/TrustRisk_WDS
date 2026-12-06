**Trust Component Ablation on the Official BATADAL Test Set**

| Configuration | Attacks preserved | Action attacks | Review attacks | Attacks lost | Action FA events | Review FA events | Mean delay (h) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Full Trust Score (3-term: 0.30 PCS + 0.40(1-UQS) + 0.30 ERS) | 7/7 | 1 | 6 | 0 | 0 | 2 | 5.71 |
| Ablate PCS (w_uqs=0.57, w_ers=0.43) | 5/7 | 0 | 5 | 2 | 0 | 3 | 17.71 |
| Ablate UQS (w_pcs=0.50, w_ers=0.50) | 7/7 | 7 | 0 | 0 | 0 | 3 | 6.57 |
| Ablate ERS (w_pcs=0.43, w_uqs=0.57) | 3/7 | 0 | 3 | 4 | 0 | 0 | 27.29 |
| Ablate Risk Gate (Policy 4 Trust-Only vs Policy 5 Risk-Gated) | 7/7 | 1 (P4) vs 2 (P5) | 6 (P4) vs 5 (P5) | 0 | 0 | 0 | 5.71h (P4) vs 6.86h (P5) |

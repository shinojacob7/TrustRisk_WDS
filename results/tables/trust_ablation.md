**Cross-Validation Trust Signal Ablation & ACS Evaluation (Dataset 04, 5-Fold CV)**

| Variant | Weights (PCS/UQS/ERS/ACS) | Cutoff | Attacks in Action | Review only | Action FA hours | Action FA events | Mean delay (h) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Full Trust (PCS+UQS+ERS) | 0.4/0.5/0.1/0.0 | 0.7 | 5/5 | 0 | 10 | 10 | 16 |
| Without UQS (PCS+ERS) | 0.5/0.0/0.5/0.0 | 0.95 | 5/5 | 0 | 24 | 15 | 9.4 |
| Without ERS (PCS+UQS) | 0.4/0.6/0.0/0.0 | 0.65 | 5/5 | 0 | 10 | 10 | 16 |
| PCS Only | 1.0/0.0/0.0/0.0 | 0.95 | 5/5 | 0 | 27 | 18 | 9.4 |
| With ACS (PCS+UQS+ERS+ACS) | 0.2/0.2/0.3/0.3 | 0.7 | 5/5 | 0 | 8 | 8 | 15.2 |

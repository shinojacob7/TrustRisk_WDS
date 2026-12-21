**Cross-Validation Trust Signal Ablation & ACS Evaluation (Dataset 04, 5-Fold CV)**

| Variant | Weights (PCS/UQS/ERS/ACS) | Cutoff | Attacks in Action | Review Only | Action FA Hours | Action FA Events | Mean Delay (h) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Full Trust (PCS+UQS+ERS) | 0.4/0.5/0.1/0.0 | 0.70 | 5/5 | 0 | 10 | 10 | 16.00 |
| Without UQS (PCS+ERS) | 0.5/0.0/0.5/0.0 | 0.95 | 5/5 | 0 | 24 | 15 | 9.40 |
| Without ERS (PCS+UQS) | 0.4/0.6/0.0/0.0 | 0.65 | 5/5 | 0 | 10 | 10 | 16.00 |
| PCS Only | 1.0/0.0/0.0/0.0 | 0.95 | 5/5 | 0 | 27 | 18 | 9.40 |
| With ACS (PCS+UQS+ERS+ACS) | 0.2/0.2/0.3/0.3 | 0.70 | 5/5 | 0 | 8 | 8 | 15.20 |

**Per-Signal Attack vs. False-Alarm Separability on CV Alarm Hours (Dataset 04)**

| Signal | AUROC | 95% Block-Bootstrap CI | Partial Spearman $\rho$ (given PCS) | $p$-value | Alarm Hours ($N$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PCS | 0.7723 | [0.6618, 0.8607] | --- | --- | 245 |
| UQS | 0.6403 | [0.5605, 0.7179] | 0.0478 | 0.456 | 245 |
| ERS | 0.7293 | [0.6460, 0.8216] | 0.1473 | 0.021 | 245 |
| ACS | 0.7502 | [0.6143, 0.8531] | 0.3997 | 0.0 | 245 |

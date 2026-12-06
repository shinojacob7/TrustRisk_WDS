# Task 3.6: Attribution Concentration Study

    **Dataset:** BATADAL Dataset 04  
    **Evaluation:** Five-fold leave-one-attack-event-out validation  
    **Official test dataset:** Not used  
    **ACS:** Added as a candidate fourth trust signal with weight 0.20
    ## Validation AUROC Comparison

    | Trust Signal | AUROC |
    |---|---:|
    | PCS | 0.9352 |
    | UQS | 0.8849 |
    | ERS | 0.6477 |
    | ACS | 0.6599 |

    ## ACS Experiment Results

    | policy      | attacks_preserved   |   attacks_lost |   action_fa_events |   review_fa_events |   action_fa_hours |   review_fa_hours |   mean_delay_hours |
|:------------|:--------------------|---------------:|-------------------:|-------------------:|------------------:|------------------:|-------------------:|
| Full Trust  | 5/5                 |              0 |                  4 |                 12 |                 4 |                24 |                  0 |
| Without UQS | 5/5                 |              0 |                 10 |                 10 |                19 |                15 |                  0 |
| Without ERS | 5/5                 |              0 |                  2 |                 10 |                 2 |                10 |                 10 |
| PCS Only    | 5/5                 |              0 |                 11 |                  6 |                16 |                 6 |                  0 |
| With ACS    | 5/5                 |              0 |                  0 |                 12 |                 0 |                21 |                  0 |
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

    | policy      |   attacks_to_action |   attacks_review_only |   attacks_lost |   action_fa_events |   review_fa_events |   action_fa_hours |   review_fa_hours |   mean_delay_hours |
|:------------|--------------------:|----------------------:|---------------:|-------------------:|-------------------:|------------------:|------------------:|-------------------:|
| Full Trust  |                   2 |                     3 |              0 |                  4 |                 16 |                 4 |                50 |               14.6 |
| Without UQS |                   5 |                     0 |              0 |                 13 |                 15 |                38 |                22 |                9.4 |
| Without ERS |                   0 |                     5 |              0 |                  2 |                 16 |                 2 |                17 |               11.4 |
| PCS Only    |                   5 |                     0 |              0 |                 13 |                  7 |                34 |                 7 |                9.4 |
| With ACS    |                   2 |                     3 |              0 |                  0 |                 17 |                 0 |                45 |               14   |
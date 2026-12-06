# Task 3.5: Trust Signal Contribution Ablation Study

**Dataset:** BATADAL Dataset 04  
**Evaluation:** Five-fold leave-one-attack-event-out validation  
**Official test dataset:** Not used

## Ablation Results

| policy      | attacks_preserved   |   attacks_lost |   action_fa_events |   review_fa_events |   mean_delay_hours |
|:------------|:--------------------|---------------:|-------------------:|-------------------:|-------------------:|
| Full Trust  | 5/5                 |              0 |                  4 |                 12 |                  0 |
| Without PCS | 5/5                 |              0 |                  1 |                 14 |                  9 |
| Without UQS | 5/5                 |              0 |                 10 |                 10 |                  0 |
| Without ERS | 5/5                 |              0 |                  2 |                 10 |                 10 |
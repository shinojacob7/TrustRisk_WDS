**Official BATADAL Test-Set Trust-Gated Alert Triage Results**

| Policy | Attacks preserved | Action attacks | Review attacks | Attacks lost | Action FA hours | Action FA events | Action FA 95% CI | Review FA events | Mean delay (h) | Delay 95% CI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Policy 1: Raw Detector Threshold | 7/7 | 7 | 0 | 0 | 6 | 4 | [1.0, 8.0] | 0 | 1.57 | [0.0, 3.71] |
| Policy 2: Temporal Persistence Smoothing | 7/7 | 7 | 0 | 0 | 10 | 3 | [1.0, 6.0] | 0 | 4.86 | [1.86, 8.0] |
| Policy 3: Confidence-Only Gating (PCS) | 7/7 | 7 | 0 | 0 | 0 | 0 | [0.0, 0.0] | 3 | 6.57 | [1.86, 12.86] |
| Policy 4: Trust-Gated Triage (Full ATI) | 7/7 | 3 | 4 | 0 | 0 | 0 | [0.0, 0.0] | 2 | 10.14 | [3.57, 18.57] |
| Policy 5: Trust + Risk Gate (ATI x TDCRI) | 7/7 | 2 | 5 | 0 | 0 | 0 | [0.0, 0.0] | 2 | 6.86 | [3.14, 10.57] |

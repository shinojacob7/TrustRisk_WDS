**Official BATADAL Test-Set Trust-Gated Alert Triage Results**

| Policy | Attacks preserved | Action attacks | Review attacks | Attacks lost | Action FA hours | Action FA events | Action FA 95% CI | Review FA events | Mean delay (h) | Delay 95% CI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Policy 1: Raw Detector Threshold | 7/7 | 7 | 0 | 0 | 6 | 4 | [1.0, 8.0] | 0 | 1.57 | [0.0, 3.71] |
| Policy 2: Temporal Persistence Smoothing | 7/7 | 7 | 0 | 0 | 10 | 3 | [1.0, 6.0] | 0 | 4.86 | [1.86, 8.0] |
| Policy 3: Confidence-Only Gating (PCS) | 7/7 | 7 | 0 | 0 | 0 | 0 | [0.0, 0.0] | 3 | 6.57 | [1.86, 12.86] |
| Policy 4: Trust-Gated Triage (Full ATI) | 5/7 | 3 | 2 | 2 | 0 | 0 | [0.0, 0.0] | 0 | 19.43 | [10.43, 28.0] |
| Policy 5: Trust + Risk Gate (ATI x TDCRI) | 5/7 | 1 | 4 | 2 | 0 | 0 | [0.0, 0.0] | 0 | 15.86 | [8.0, 24.15] |

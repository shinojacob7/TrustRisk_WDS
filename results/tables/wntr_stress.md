**Synthetic WNTR C-Town Stress-Test Triage Results**

| Policy | Attacks preserved | Attacks in Action | Action FA hours | Action FA events | Review FA events | Reduction vs persistence | Mean delay (h) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Policy 1: Raw Detector Threshold | 4/4 | 4 | 34 | 12 | 0 | 0.0% | 0 |
| Policy 2: Temporal Persistence Smoothing | 4/4 | 4 | 37 | 4 | 0 | +0.0% | 1.5 |
| Policy 3: Confidence-Only Gating (PCS >= 0.85) | 4/4 | 3 | 16 | 3 | 4 | +25.0% | 1.5 |
| Policy 4: Trust-Gated Triage (Full ATI) | 4/4 | 3 | 4 | 4 | 11 | +0.0% | 1.5 |
| Policy 5: Trust + Risk Gate (ATI x TDCRI) | 4/4 | 4 | 21 | 3 | 5 | +25.0% | 1.5 |

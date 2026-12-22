**Synthetic WNTR C-Town Stress-Test Triage Results**

| Policy | Attacks preserved | Attacks in Action | Attacks Review-only | Attacks lost | Action FA hours | Action FA events | Review FA events | Mean delay (h) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Policy 1: Raw Detector Threshold | 4/4 | 4 | 0 | 0 | 34 | 12 | 0 | 0 |
| Policy 2: Temporal Persistence Smoothing | 4/4 | 4 | 0 | 0 | 37 | 4 | 0 | 1.5 |
| Policy 3: Confidence-Only Gating (PCS >= 0.90) | 4/4 | 3 | 1 | 0 | 14 | 3 | 4 | 1.67 |
| Policy 4: Trust-Gated Triage (Frozen ATI) | 2/4 | 0 | 2 | 2 | 0 | 0 | 0 | None |

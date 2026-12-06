# WNTR C-Town Synthetic Demand-Surge Stress Test

## Experiment Description

**Dataset**: WNTR-simulated C-Town network telemetry  
**Duration**: 336 hours  
**Synthetic demand-surge scenarios**: 4  
**Demand-surge hours**: 96  
**Normal operating hours**: 240  

**Detector**: Frozen BATADAL-trained detector.  
**Detector retrained on WNTR data**: No.

This experiment evaluates the existing detector and triage policies
on synthetic demand-surge scenarios generated using the WNTR C-Town
network. The scenarios are synthetic stress-test inputs and should
not be interpreted as independently validated cyberattacks.

## 1. Triage Policy Results

| Triage Policy | Action | Review Only | Lost | Action FA Hours | Action FA Events | Review FA Hours | Review FA Events | Mean Delay (h) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Policy 1: Raw Detector Threshold | 4 | 0 | 0 | 34 | 12 | 0 | 0 | 0.0 |
| Policy 2: Temporal Persistence Smoothing | 4 | 0 | 0 | 37 | 4 | 0 | 0 | 1.5 |
| Policy 3: Confidence-Only Gating (PCS >= 0.85) | 3 | 1 | 0 | 16 | 3 | 21 | 4 | 1.67 |
| Policy 4: Trust-Gated Triage (Full ATI) | 3 | 1 | 0 | 4 | 4 | 30 | 11 | 1.67 |
| Policy 5: Trust + Risk Gate (ATI x TDCRI) | 4 | 0 | 0 | 21 | 3 | 13 | 5 | 1.5 |


## 2. Scenario Detection Summary

- **Policy 1: Raw Detector Threshold**: 4 scenarios reached Action, 0 reached Review only, and 0 were not detected.
- **Policy 2: Temporal Persistence Smoothing**: 4 scenarios reached Action, 0 reached Review only, and 0 were not detected.
- **Policy 3: Confidence-Only Gating (PCS >= 0.85)**: 3 scenarios reached Action, 1 reached Review only, and 0 were not detected.
- **Policy 4: Trust-Gated Triage (Full ATI)**: 3 scenarios reached Action, 1 reached Review only, and 0 were not detected.
- **Policy 5: Trust + Risk Gate (ATI x TDCRI)**: 4 scenarios reached Action, 0 reached Review only, and 0 were not detected.

## 3. Evaluation Notes

- Action indicates that a scenario produced an Action-tier alert.
- Review only indicates that a scenario produced a Review-tier alert
  without an Action-tier alert.
- Lost indicates that neither Action nor Review was triggered.
- False-alarm hours and events are calculated during normal operating hours.
- Mean action delay is calculated only for scenarios that reached Action.
  It is measured in hours from the beginning of each scenario.


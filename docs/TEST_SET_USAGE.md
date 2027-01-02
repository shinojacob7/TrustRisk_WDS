# Official Test Set Usage Record

## Purpose

This document records known uses of the official BATADAL test set. The detector was originally evaluated using a frozen configuration. Subsequent triage and trust experiments used the test data after test labels had become visible. These later evaluations are exploratory and must not be presented as independent validation.

## Recorded Uses

| Date | Associated commit | Purpose | Configuration / provenance |
|---|---|---|---|
| 19 October 2026 | `7090278` | Original single-shot detector and triage test evaluation (Task 3.1). | Original configuration SHA-256: `c69ef2bbe33e8631b851e146636aa89f00514ebb504b9ea481ea78ec6f5032ee`. |
| 3 December 2026 | `a6fb596` | Downstream triage evaluation and regeneration of test result reports and tables. | Configuration SHA-256 recorded in the project: `c69ef2bbe33e8631b851e146636aa89f00514ebb504b9ea481ea78ec6f5032ee`. Exploratory because test labels were already visible. |
| 4 December 2026 | `7252df8` | Subsequent test evaluation using `--force`; test report configuration hash was corrected. | The report hash was changed to `a4a1b4e215dd479ef78153cfdcda188b7985eb565dd8732ebe0709b533c1ce28`. The original October hash remains associated with the October evaluation. |
| 26 December 2026 | `bfec56e` | Correction run of core triage after computing TS from the frozen weights (Task 3.1). Old report archived as `results/archive/core_triage_experiment_2026-12-04.json` and `.md`. | Configuration SHA-256: `a4a1b4e215dd479ef78153cfdcda188b7985eb565dd8732ebe0709b533c1ce28`; command: `python experiments/run_core_triage_experiment.py --confirm-test-use --force`; no settings changed (computation correction only). |

## Important Provenance Notes

- Git commit timestamps identify when project changes were committed; they do not independently establish exact experiment execution times.
- The October 19 report's original configuration hash is preserved in `results/v3/test_report.json`.
- The December 6 `results/manifests/triage_test.json` was generated from an existing result and explicitly states that the experiment was not rerun.
- Later test-set evaluations are exploratory and must not be treated as independent validation.
- The WNTR manifest records the actual invocation through `sys.argv`.

## Current Status

Four historical test-set uses have been identified and recorded. Any future correction run must be recorded here only after execution, including its actual date, commit, configuration SHA-256, command, purpose, and whether any settings changed afterwards.

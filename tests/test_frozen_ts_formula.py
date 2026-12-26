import json
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def runs(mask):
    idx = np.flatnonzero(np.asarray(mask))
    if idx.size == 0:
        return []
    return [(int(g[0]), int(g[-1])) for g in np.split(idx, np.flatnonzero(np.diff(idx) != 1) + 1)]

def test_policy4_matches_frozen_weight_ts_formula():
    cfg = json.loads((ROOT / "trust_frozen_config.json").read_text())
    w = cfg["trust_weights_3term"]
    w_pcs, w_uqs, w_ers = float(w["w_pcs"]), float(w["w_uqs"]), float(w["w_ers"])
    action_thr = float(cfg["ati_bands"]["action_threshold"])
    review_thr = float(cfg["ati_bands"]["review_threshold"])

    df = pd.read_csv(ROOT / "results" / "v3" / "trust_pipeline_clean.csv")
    y = df["y_true"].values
    pcs = df["PCS"].values
    uqs = df["UQS"].values
    ers = df["ERS"].values
    alarm_per = df["alarm_persist"].values

    ts = np.clip(w_pcs * pcs + w_uqs * (1.0 - uqs) + w_ers * ers, 0.0, 1.0)
    action_mask = (alarm_per == 1) & (ts >= action_thr)
    review_mask = (alarm_per == 1) & (ts >= review_thr) & (ts < action_thr)

    attack_events = runs(y == 1)
    normal_mask = (y == 0)
    attacks_action = attacks_review_only = attacks_lost = 0
    delays = []
    for s, e in attack_events:
        act_seg = action_mask[s:e+1]
        rev_seg = review_mask[s:e+1]
        if act_seg.any():
            attacks_action += 1
            delays.append(int(np.argmax(act_seg)))
        elif rev_seg.any():
            attacks_review_only += 1
            delays.append(int(np.argmax(rev_seg)))
        else:
            attacks_lost += 1
            delays.append(int(e - s + 1))

    mean_delay = round(float(np.mean(delays)) if delays else 0.0, 2)
    action_fa_hours = int((action_mask & normal_mask).sum())
    action_fa_events = len(runs(action_mask & normal_mask))

    report = json.loads((ROOT / "results" / "core_triage_experiment.json").read_text())
    p4 = report["headline_policies"][3]
    assert p4["Policy"].startswith("Policy 4")
    assert p4["attacks_action"] == attacks_action
    assert p4["attacks_review_only"] == attacks_review_only
    assert p4["attacks_lost"] == attacks_lost
    assert p4["action_fa_hours"] == action_fa_hours
    assert p4["unnecessary_responses"] == action_fa_events
    assert pytest.approx(p4["mean_delay_hours"], abs=1e-2) == mean_delay

    src = (ROOT / "experiments" / "run_core_triage_experiment.py").read_text()
    assert 'df["TS"]' not in src

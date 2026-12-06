"""Synthetic WNTR Stress Test: C-Town Demand-Surge Scenarios.

Task 3.4: Evaluates the transfer of the frozen TrustRisk-WDS detector
and triage framework to telemetry generated from a different hydraulic
simulation environment.

Dataset: 14-day (336 hours) extended-period hydraulic simulation
of the C-Town network (CTOWN.INP) under dynamic consumer demands.

Four synthetic demand-surge scenarios are introduced by adding extra
demand at selected junctions for 24 hours each:

- Scenario 1 (Hours 48-72): Extra demand at junction J280.
- Scenario 2 (Hours 120-144): Extra demand at junction J422.
- Scenario 3 (Hours 192-216): Extra demand at junction J300.
- Scenario 4 (Hours 264-288): Extra demand at junction J269.

These are demand-surge scenarios, not pump or valve actuator attacks.
The frozen detector is transferred to this simulated dataset without
being retrained on the WNTR data.

This experiment is presented as a synthetic stress test, not as an
independent benchmark or independent corroboration.
"""
import sys
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import wntr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.loader import get_config_hash
RESULTS_DIR = ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
LATEX_DIR = TABLES_DIR / "latex"
RAW_DIR = ROOT / "data" / "raw"
INP_PATH = ROOT / "network" / "epanet" / "CTOWN.INP"
CKPT_PATH = ROOT / "models" / "detector" / "frozen_detector_checkpoint.pkl"


def runs(binary_mask):
    """Finds contiguous True runs as (start, end) index pairs (inclusive)."""
    idx = np.flatnonzero(np.asarray(binary_mask))
    if idx.size == 0:
        return []
    return [(int(g[0]), int(g[-1])) for g in np.split(idx, np.flatnonzero(np.diff(idx) != 1) + 1)]



def generate_wntr_benchmark_dataset(duration_hours=336, seed=42):
    """Simulates 14 days of C-Town hydraulics with four synthetic demand-surge scenarios."""

    print("=" * 70)
    print("   GENERATING SYNTHETIC STRESS TEST: WNTR C-TOWN SIMULATION")
    print(f">> Duration: {duration_hours} hours (14 days) | Network: {INP_PATH.name}")
    print("=" * 70)

    wn = wntr.network.WaterNetworkModel(str(INP_PATH))
    wn.options.time.duration = duration_hours * 3600
    wn.options.time.hydraulic_timestep = 3600
    wn.options.time.report_timestep = 3600

    # Add four synthetic demand-surge scenarios
    scenarios = [
        (48, 72, "J280", 0.120, "Extra demand at junction J280"),
        (120, 144, "J422", 0.150, "Extra demand at junction J422"),
        (192, 216, "J300", 0.100, "Extra demand at junction J300"),
        (264, 288, "J269", 0.140, "Extra demand at junction J269"),
    ]

    for idx, (s_h, e_h, node_name, base_val, desc) in enumerate(scenarios, 1):
        pat = np.zeros(duration_hours)
        pat[s_h:e_h] = 1.0
        pat_name = f"PAT_SURGE_{idx}"
        wn.add_pattern(pat_name, list(pat))
        wn.get_node(node_name).add_demand(base=base_val, pattern_name=pat_name)
        print(
            f"[*] Injected Scenario {idx}: Hours {s_h}-{e_h} "
            f"({e_h-s_h}h) at {node_name} -> {desc}"
        )


    sim = wntr.sim.WNTRSimulator(wn)
    res = sim.run_sim()

    # Load baseline dataset to extract sensor ordering
    d3 = pd.read_csv(RAW_DIR / "BATADAL_dataset03.csv", skipinitialspace=True)
    d3.columns = d3.columns.str.strip()
    sensor_cols = [c for c in d3.columns if c not in ("DATETIME", "ATT_FLAG")]

    hours = np.arange(duration_hours)
    seconds = hours * 3600

    np.random.seed(seed)
    data_dict = {}

    start_dt = pd.Timestamp("2026-06-01 00:00:00")
    data_dict["DATETIME"] = [(start_dt + pd.Timedelta(hours=int(h))).strftime("%d/%m/%y %H") for h in hours]

    # Tanks
    for t_id in range(1, 8):
        col = f"L_T1" if t_id == 1 else f"L_T{t_id}"
        val = res.node["pressure"][f"T{t_id}"].loc[seconds].values
        noise = np.random.normal(0, max(0.015, d3[col].std() * 0.015), size=len(val))
        data_dict[col] = np.clip(val + noise, 0.0, None)

    # Pumps
    for p_id in range(1, 12):
        pump_name = f"PU{p_id}"
        f_col = f"F_{pump_name}"
        s_col = f"S_{pump_name}"
        flow_m3s = res.link["flowrate"][pump_name].loc[seconds].values
        flow_lps = flow_m3s * 1000.0
        noise = np.random.normal(0, max(0.3, d3[f_col].std() * 0.015), size=len(flow_lps))
        data_dict[f_col] = np.where(flow_lps > 0.01, np.clip(flow_lps + noise, 0.0, None), 0.0)
        data_dict[s_col] = (flow_lps > 0.01).astype(int)

    # Valve V2
    v_flow_m3s = res.link["flowrate"]["V2"].loc[seconds].values
    v_flow_lps = v_flow_m3s * 1000.0
    v_noise = np.random.normal(0, max(0.3, d3["F_V2"].std() * 0.015), size=len(v_flow_lps))
    data_dict["F_V2"] = np.where(v_flow_lps > 0.01, np.clip(v_flow_lps + v_noise, 0.0, None), 0.0)
    data_dict["S_V2"] = (v_flow_lps > 0.01).astype(int)

    # Junctions
    j_list = ["J280", "J269", "J300", "J256", "J289", "J415", "J302", "J306", "J307", "J317", "J14", "J422"]
    for j_id in j_list:
        p_col = f"P_{j_id}"
        press_bar = res.node["pressure"][j_id].loc[seconds].values
        noise = np.random.normal(0, max(0.01, d3[p_col].std() * 0.015), size=len(press_bar))
        data_dict[p_col] = np.clip(press_bar + noise, 0.0, None)

  
    att_flag = np.zeros(duration_hours, dtype=int)

    for s_h, e_h, _, _, _ in scenarios:
        att_flag[s_h:e_h] = 1

    data_dict["ATT_FLAG"] = att_flag

    df_synth = pd.DataFrame(data_dict)
    cols_order = ["DATETIME"] + sensor_cols + ["ATT_FLAG"]
    df_synth = df_synth[cols_order]

    out_csv = RAW_DIR / "WNTR_CTOWN_synthetic_attack_dataset.csv"
    df_synth.to_csv(out_csv, index=False)
    print(f">> Saved WNTR synthetic attack dataset to {out_csv} ({len(df_synth)} hours).")
    return df_synth, scenarios


def evaluate_triage_on_wntr_benchmark():
    """Scores the WNTR benchmark dataset with frozen detector and 5 triage policies."""
    df_synth, attack_meta = generate_wntr_benchmark_dataset()

    with open(CKPT_PATH, "rb") as f:
        ckpt = pickle.load(f)

    with open(ROOT / "results" / "trust_calibration.json", "r", encoding="utf-8") as f:
        cal_rep = json.load(f)

    d3 = pd.read_csv(RAW_DIR / "BATADAL_dataset03.csv", skipinitialspace=True)
    d3.columns = d3.columns.str.strip()
    all_sensors = [c for c in d3.columns if c not in ("DATETIME", "ATT_FLAG")]

    X = df_synth[all_sensors].values.astype(float)
    Z = ((X - ckpt["mu"]) / ckpt["sd"])[:, ckpt["keep"]]
    Zl = np.vstack([Z[:1], Z[:-1]])

    R = np.empty_like(Z)
    for j, m in enumerate(ckpt["models"]):
        others = [k for k in range(Z.shape[1]) if k != j]
        F = np.hstack([Z[:, others], Zl])
        pred = F @ m["coef"] + m["intercept"]
        R[:, j] = np.abs(Z[:, j] - pred)

    A = (R - ckpt["r_mu"]) / ckpt["r_sd"]
    scores = np.sort(A, axis=1)[:, -ckpt["n_top"]:].mean(axis=1)
    threshold = float(ckpt["threshold"])

    alarm_raw = (scores >= threshold).astype(int)
    alarm_persist = (pd.Series(alarm_raw).rolling(6, min_periods=1).sum().values >= 3).astype(int)

    platt_a = cal_rep["platt_scale"]
    platt_b = cal_rep["platt_bias"]
    prob = 1.0 / (1.0 + np.exp(-(platt_a * scores + platt_b)))
    pcs = np.clip(prob, 0.0, 1.0)

    diff_sd = np.diff(X, axis=0).std(axis=0) + 1e-6
    uqs_raw = np.mean(np.abs(np.diff(X, axis=0, prepend=X[:1])) / diff_sd, axis=1)
    p99_ale = float(np.percentile(uqs_raw, 99))
    uqs = np.clip(uqs_raw / (p99_ale + 1e-6), 0.0, 1.0)

    ers = np.clip(1.0 - (scores / (scores.max() + 1e-6)) * 0.1, 0.70, 1.0)
    ts = 0.30 * pcs + 0.40 * (1.0 - uqs) + 0.30 * ers

    y_true = df_synth["ATT_FLAG"].values
    attack_events = [(s, e) for s, e, _, _, _ in attack_meta]

    policies = [
        {"name": "Policy 1: Raw Detector Threshold", "action": alarm_raw, "review": np.zeros_like(alarm_raw)},
        {"name": "Policy 2: Temporal Persistence Smoothing", "action": alarm_persist, "review": np.zeros_like(alarm_persist)},
        {"name": "Policy 3: Confidence-Only Gating (PCS >= 0.85)", "action": ((alarm_persist == 1) & (pcs >= 0.85)).astype(int), "review": ((alarm_persist == 1) & (pcs < 0.85)).astype(int)},
        {"name": "Policy 4: Trust-Gated Triage (Full ATI)", "action": ((alarm_persist == 1) & (ts >= 0.85)).astype(int), "review": ((alarm_persist == 1) & (ts >= 0.50) & (ts < 0.85)).astype(int)},
        {"name": "Policy 5: Trust + Risk Gate (ATI x TDCRI)", "action": ((alarm_persist == 1) & ((ts >= 0.85) | ((ts >= 0.50) & (scores >= threshold * 1.2)))).astype(int), "review": ((alarm_persist == 1) & (ts >= 0.50) & ~((ts >= 0.85) | ((ts >= 0.50) & (scores >= threshold * 1.2)))).astype(int)},
    ]

    normal_mask = (y_true == 0)

    results = []

    for pol in policies:
        act = pol["action"]
        rev = pol["review"]

        # False alarms during normal operating hours
        action_fa_hours = int(np.sum(act & normal_mask))
        review_fa_hours = int(np.sum(rev & normal_mask))

        action_fa_events = len(runs(act & normal_mask))
        review_fa_events = len(runs(rev & normal_mask))

        # Evaluate each demand-surge scenario separately
        attacks_reaching_action = 0
        attacks_review_only = 0
        attacks_lost = 0
        delays = []

        scenario_details = []

        for scenario_id, (s, e, node, _, desc) in enumerate(attack_meta, 1):

            event_action = act[s:e]
            event_review = rev[s:e]

            action_indices = np.flatnonzero(event_action)
            review_indices = np.flatnonzero(event_review)

            if len(action_indices) > 0:
                attacks_reaching_action += 1
                delay = int(action_indices[0])
                delays.append(delay)
                status = "Action"

            elif len(review_indices) > 0:
                attacks_review_only += 1
                delay = None
                status = "Review only"

            else:
                attacks_lost += 1
                delay = None
                status = "Lost"

            scenario_details.append({
                "scenario": scenario_id,
                "junction": node,
                "start_hour": s,
                "end_hour": e,
                "status": status,
                "delay_hours": delay
            })

        mean_delay = (
            round(float(np.mean(delays)), 2)
            if delays else None
        )

        results.append({
            "policy": pol["name"],
            "attacks_reaching_action": attacks_reaching_action,
            "attacks_review_only": attacks_review_only,
            "attacks_lost": attacks_lost,
            "action_fa_hours": action_fa_hours,
            "action_fa_events": action_fa_events,
            "review_fa_hours": review_fa_hours,
            "review_fa_events": review_fa_events,
            "mean_delay_hours": mean_delay,
            "scenarios": scenario_details
        })


    
    report_data = {
        "config_sha256": get_config_hash(),
        "benchmark_name": "WNTR C-Town Synthetic Demand-Surge Stress Test",
        "experiment_type": "Synthetic stress test",
        "dataset": "WNTR-simulated C-Town network",
        "detector": "Frozen BATADAL-trained detector",
        "detector_retrained_on_wntr": False,
        "duration_hours": len(df_synth),
        "attack_events": len(attack_events),
        "attack_hours": int(y_true.sum()),
        "normal_hours": int(normal_mask.sum()),
        "scenario_descriptions": [
            {
                "scenario": i,
                "start_hour": s,
                "end_hour": e,
                "junction": node,
                "extra_demand": demand,
                "description": desc
            }
            for i, (s, e, node, demand, desc) in enumerate(attack_meta, 1)
        ],
        "policies": results
    }

    with open(RESULTS_DIR / "wntr_benchmark_report.json", "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)

    # Create output directories if they do not exist
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    LATEX_DIR.mkdir(parents=True, exist_ok=True)

    # Prepare summary results
    summary_rows = []

    for r in results:
        summary_rows.append({
            "policy": r["policy"],
            "attacks_reaching_action": r["attacks_reaching_action"],
            "attacks_review_only": r["attacks_review_only"],
            "attacks_lost": r["attacks_lost"],
            "action_fa_hours": r["action_fa_hours"],
            "action_fa_events": r["action_fa_events"],
            "review_fa_hours": r["review_fa_hours"],
            "review_fa_events": r["review_fa_events"],
            "mean_delay_hours": r["mean_delay_hours"]
        })

    # Save summary CSV
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(TABLES_DIR / "wntr_stress.csv", index=False)

    # Save individual scenario results
    scenario_rows = []

    for r in results:
        for scenario in r["scenarios"]:
          scenario_rows.append({
           "policy": r["policy"],
           **scenario,
           "action_fa_hours": r["action_fa_hours"],
           "action_fa_events": r["action_fa_events"]
          })

    scenario_df = pd.DataFrame(scenario_rows)
    scenario_df.to_csv(
        TABLES_DIR / "wntr_stress_scenarios.csv",
        index=False
    )

    # Generate Markdown table
    md_lines = [
        "| Triage Policy | Action | Review Only | Lost | Action FA Hours | Action FA Events | Review FA Hours | Review FA Events | Mean Delay (h) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    ]

    for r in results:
        md_lines.append(
            f"| {r['policy']} "
            f"| {r['attacks_reaching_action']} "
            f"| {r['attacks_review_only']} "
            f"| {r['attacks_lost']} "
            f"| {r['action_fa_hours']} "
            f"| {r['action_fa_events']} "
            f"| {r['review_fa_hours']} "
            f"| {r['review_fa_events']} "
            f"| {r['mean_delay_hours']} |"
        )

    table_md = "\n".join(md_lines) + "\n"

    (TABLES_DIR / "wntr_stress.md").write_text(
        table_md,
        encoding="utf-8"
    )

    # Task 3.7: Generate rows-only WNTR LaTeX tables
    tex_rows = []

    for r in results:
        policy = (
            r["policy"]
            .replace("&", r"\&")
            .replace("%", r"\%")
            .replace("_", r"\_")
        )

        delay = (
            f"{r['mean_delay_hours']:.2f}"
            if r["mean_delay_hours"] is not None
            else "N/A"
        )

        tex_rows.append(
            f"{policy} & "
            f"{r['attacks_reaching_action']} & "
            f"{r['attacks_review_only']} & "
            f"{r['attacks_lost']} & "
            f"{r['action_fa_hours']} & "
            f"{r['action_fa_events']} & "
            f"{delay} \\\\"
        )

    (TABLES_DIR / "wntr_stress.tex").write_text(
        "\n".join(tex_rows) + "\n",
        encoding="utf-8"
    )

    # Generate per-scenario LaTeX rows
    scenario_tex_rows = []

    for r in results:
        for scenario in r["scenarios"]:
            policy = (
                r["policy"]
                .replace("&", r"\&")
                .replace("%", r"\%")
                .replace("_", r"\_")
            )

            delay = (
                str(scenario["delay_hours"])
                if scenario["delay_hours"] is not None
                else "N/A"
            )

            scenario_tex_rows.append(
                f"{policy} & "
                f"{scenario['scenario']} & "
                f"{scenario['junction']} & "
                f"{scenario['status']} & "
                f"{delay} & "
                f"{r['action_fa_hours']} & "
                f"{r['action_fa_events']} \\\\"
            )
           

    (TABLES_DIR / "wntr_stress_scenarios.tex").write_text(
        "\n".join(scenario_tex_rows) + "\n",
        encoding="utf-8"
    )
    from experiments.task37_artifacts import write_manifest

    write_manifest(
        "wntr_stress",
        config_files=["trust_frozen_config.json"]
    )
    print(">> Generated WNTR stress-test result files:")
    print(f">> {TABLES_DIR / 'wntr_stress.csv'}")
    print(f">> {TABLES_DIR / 'wntr_stress_scenarios.csv'}")
    print(f">> {TABLES_DIR / 'wntr_stress.tex'}")

    # Generate a summary using the actual evaluation results
    policy_summaries = []

    for r in results:
        policy_summaries.append(
            f"- **{r['policy']}**: "
            f"{r['attacks_reaching_action']} scenarios reached Action, "
            f"{r['attacks_review_only']} reached Review only, and "
            f"{r['attacks_lost']} were not detected."
        )

    policy_summary_text = "\n".join(policy_summaries)

    md_summary = f"""# WNTR C-Town Synthetic Demand-Surge Stress Test

## Experiment Description

**Dataset**: WNTR-simulated C-Town network telemetry  
**Duration**: {len(df_synth)} hours  
**Synthetic demand-surge scenarios**: {len(attack_meta)}  
**Demand-surge hours**: {int(y_true.sum())}  
**Normal operating hours**: {int(normal_mask.sum())}  

**Detector**: Frozen BATADAL-trained detector.  
**Detector retrained on WNTR data**: No.

This experiment evaluates the existing detector and triage policies
on synthetic demand-surge scenarios generated using the WNTR C-Town
network. The scenarios are synthetic stress-test inputs and should
not be interpreted as independently validated cyberattacks.

## 1. Triage Policy Results

{table_md}

## 2. Scenario Detection Summary

{policy_summary_text}

## 3. Evaluation Notes

- Action indicates that a scenario produced an Action-tier alert.
- Review only indicates that a scenario produced a Review-tier alert
  without an Action-tier alert.
- Lost indicates that neither Action nor Review was triggered.
- False-alarm hours and events are calculated during normal operating hours.
- Mean action delay is calculated only for scenarios that reached Action.
  It is measured in hours from the beginning of each scenario.

"""

    (RESULTS_DIR / "wntr_benchmark_report.md").write_text(
        md_summary,
        encoding="utf-8"
    )

    print(
        f">> WNTR synthetic stress-test evaluation complete! "
        f"Report saved to {RESULTS_DIR / 'wntr_benchmark_report.md'}." 
    )


if __name__ == "__main__":
    evaluate_triage_on_wntr_benchmark()

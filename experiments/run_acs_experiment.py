"""Tasks 3.5 & 3.6: Trust Signal Contribution Ablation & Attribution Concentration (ACS) Study.

Evaluates the contribution of PCS, UQS, ERS, and candidate signal ACS using
Dataset 04 5-fold leave-one-attack-event-out cross-validation ONLY.
The official test dataset is NOT used.

Implements:
1. Fold-isolated ERS (passes fold detector checkpoint via det.to_checkpoint()).
2. Independent per-variant grid search under the pre-registered selection rule:
   (i) all held-out attacks reach the ACTION tier (5/5, or >= 4/5 fallback);
   (ii) minimize Action FA HOURS (primary);
   (iii) minimize mean delay to action;
   (iv) tie-breaker: max w_pcs, max action_cutoff.
3. Per-signal AUROC (with moving-block bootstrap 95% CI) and partial Spearman rho
   controlling for PCS on cross-validation persistence alarm hours.
"""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.v3_residual.common import (
    load_series,
    sensor_columns,
    runs,
    margin_free_pool,
    persist,
    ResidualDetector,
)
from models.trust.unified_trust_engine import (
    PredictionConfidenceCalibrator,
    EpistemicUncertaintyQuantifier,
    ExplanationReliabilityEstimator,
)
from experiments.results_writer import write_table, write_manifest

RESULTS_DIR = ROOT / "results" / "v3"
TABLES_DIR = ROOT / "results" / "tables"
CSV_TABLES_DIR = TABLES_DIR / "csv"
LATEX_DIR = TABLES_DIR / "latex"
for d in (RESULTS_DIR, TABLES_DIR, CSV_TABLES_DIR, LATEX_DIR):
    d.mkdir(parents=True, exist_ok=True)

DATA_PATH = ROOT / "data" / "raw" / "BATADAL_dataset04.csv"


def build_validation_folds():
    d4 = load_series(DATA_PATH)
    names = sensor_columns(d4)
    X = d4[names].values.astype(float)
    lab = d4["ATT_FLAG"].values
    events = runs(lab == 1)
    pool = margin_free_pool(lab, margin=48)
    blocks = np.array_split(pool, len(events))
    if len(events) != 5 or len(blocks) != 5:
        raise ValueError(f"Expected 5 events and 5 blocks, got {len(events)} and {len(blocks)}")
    return d4, names, X, lab, events, pool, blocks


def collect_fold_signals(alpha=10.0, n_top=3, q=99.0, k_persist=3, n_persist=6):
    d4, names, X, lab, events, pool, blocks = build_validation_folds()
    fold_data = []
    idx = np.arange(len(lab))

    for k, (es, ee) in enumerate(events):
        vb = blocks[k]
        gap = (idx >= vb.min() - 24) & (idx <= vb.max() + 24)
        held = np.zeros(len(lab), dtype=bool)
        held[max(0, es - 48): ee + 49] = True
        train_idx = np.array([i for i in pool if not gap[i] and not held[i]])

        det = ResidualDetector(alpha, n_top).fit(X, train_idx, names)
        thr = det.threshold(q)
        A, scores = det.score(X)

        # Attribution Concentration Score (ACS): top-2 positive z-scores / sum of positive z-scores
        positive_A = np.maximum(A, 0.0)
        sorted_A = np.sort(positive_A, axis=1)
        acs = np.zeros(len(A), dtype=float)
        positive_sum = positive_A.sum(axis=1)
        valid = positive_sum > 0
        acs[valid] = (sorted_A[valid, -1] + sorted_A[valid, -2]) / positive_sum[valid]

        raw_alarms = (scores > thr).astype(int)
        alarms = persist(raw_alarms, k_persist, n_persist)

        train_att_idx = [i for i in np.flatnonzero(lab == 1) if not (es <= i <= ee)]
        train_val_idx = np.concatenate([train_att_idx, train_idx])
        y_train_val = np.concatenate([
            np.ones(len(train_att_idx), dtype=int),
            np.zeros(len(train_idx), dtype=int),
        ])

        calibrator = PredictionConfidenceCalibrator().fit(scores[train_val_idx], y_train_val)
        pcs = calibrator.predict_prob(scores)

        uq = EpistemicUncertaintyQuantifier(n_estimators=10, block_size=24).fit(X[train_idx])
        uqs = uq.compute_uqs(X)

        Z = ((X - det.mu) / det.sd)[:, det.keep]
        ers = ExplanationReliabilityEstimator(checkpoint=det.to_checkpoint()).compute_ers(Z)

        fold_data.append({
            "fold": k,
            "es": es,
            "ee": ee,
            "vb": vb,
            "al_ev": alarms[es:ee + 1],
            "pcs_ev": pcs[es:ee + 1],
            "uqs_ev": uqs[es:ee + 1],
            "ers_ev": ers[es:ee + 1],
            "acs_ev": acs[es:ee + 1],
            "al_nb": alarms[vb],
            "pcs_nb": pcs[vb],
            "uqs_nb": uqs[vb],
            "ers_nb": ers[vb],
            "acs_nb": acs[vb],
        })

    return fold_data


def evaluate_weights_and_cutoff(fold_data, w_pcs, w_uqs, w_ers, w_acs, action_cutoff, review_cutoff=0.50):
    attacks_to_action = 0
    attacks_review_only = 0
    attacks_lost = 0
    action_fa_events = 0
    review_fa_events = 0
    action_fa_hours = 0
    review_fa_hours = 0
    delays_to_action = []

    for fd in fold_data:
        ts_ev = (
            w_pcs * fd["pcs_ev"]
            + w_uqs * (1.0 - fd["uqs_ev"])
            + w_ers * fd["ers_ev"]
            + w_acs * fd["acs_ev"]
        )
        ts_nb = (
            w_pcs * fd["pcs_nb"]
            + w_uqs * (1.0 - fd["uqs_nb"])
            + w_ers * fd["ers_nb"]
            + w_acs * fd["acs_nb"]
        )

        al_ev = fd["al_ev"] == 1
        act_ev = al_ev & (ts_ev >= action_cutoff)
        rev_ev = al_ev & (ts_ev >= review_cutoff) & (ts_ev < action_cutoff)

        if act_ev.any():
            attacks_to_action += 1
            delays_to_action.append(int(np.argmax(act_ev)))
        elif rev_ev.any():
            attacks_review_only += 1
            delays_to_action.append(len(ts_ev))
        else:
            attacks_lost += 1
            delays_to_action.append(len(ts_ev))

        al_nb = fd["al_nb"] == 1
        act_nb = al_nb & (ts_nb >= action_cutoff)
        rev_nb = al_nb & (ts_nb >= review_cutoff) & (ts_nb < action_cutoff)

        action_fa_hours += int(np.sum(act_nb))
        review_fa_hours += int(np.sum(rev_nb))
        action_fa_events += len(runs(act_nb))
        review_fa_events += len(runs(rev_nb))

    return {
        "w_pcs": round(w_pcs, 2),
        "w_uqs": round(w_uqs, 2),
        "w_ers": round(w_ers, 2),
        "w_acs": round(w_acs, 2),
        "action_cutoff": round(action_cutoff, 2),
        "attacks_to_action": attacks_to_action,
        "attacks_review_only": attacks_review_only,
        "attacks_lost": attacks_lost,
        "action_fa_hours": action_fa_hours,
        "action_fa_events": action_fa_events,
        "review_fa_hours": review_fa_hours,
        "review_fa_events": review_fa_events,
        "mean_delay_hours": round(float(np.mean(delays_to_action)), 2),
    }


def select_best_for_variant(fold_data, name, weight_grid, cutoffs):
    candidates = []
    for w_pcs, w_uqs, w_ers, w_acs in weight_grid:
        for c in cutoffs:
            res = evaluate_weights_and_cutoff(fold_data, w_pcs, w_uqs, w_ers, w_acs, c)
            candidates.append(res)

    full_action = [r for r in candidates if r["attacks_to_action"] == 5 and r["attacks_lost"] == 0]
    pool = full_action if full_action else [r for r in candidates if r["attacks_to_action"] >= 4 and r["attacks_lost"] == 0]
    if not pool:
        pool = candidates

    best = min(
        pool,
        key=lambda r: (
            -r["attacks_to_action"],
            r["action_fa_hours"],
            r["mean_delay_hours"],
            -r["w_pcs"],
            -r["action_cutoff"],
        ),
    )
    best = dict(best)
    best["policy"] = name
    return best


def run_ablation_cv(fold_data):
    cutoffs = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    steps = [round(i * 0.1, 1) for i in range(11)]

    grid_full = [
        (wp, wu, round(1.0 - wp - wu, 1), 0.0)
        for wp in steps
        for wu in steps
        if wp + wu <= 1.0001
    ]
    grid_no_uqs = [(wp, 0.0, round(1.0 - wp, 1), 0.0) for wp in steps]
    grid_no_ers = [(wp, round(1.0 - wp, 1), 0.0, 0.0) for wp in steps]
    grid_pcs_only = [(1.0, 0.0, 0.0, 0.0)]
    grid_with_acs = [
        (wp, wu, we, round(1.0 - wp - wu - we, 1))
        for wp in steps
        for wu in steps
        for we in steps
        if wp + wu + we <= 1.0001 and round(1.0 - wp - wu - we, 1) >= 0.0
    ]

    variants = [
        ("Full Trust (PCS+UQS+ERS)", grid_full),
        ("Without UQS (PCS+ERS)", grid_no_uqs),
        ("Without ERS (PCS+UQS)", grid_no_ers),
        ("PCS Only", grid_pcs_only),
        ("With ACS (PCS+UQS+ERS+ACS)", grid_with_acs),
    ]

    rows = [select_best_for_variant(fold_data, name, grid, cutoffs) for name, grid in variants]
    return pd.DataFrame(rows)


def compute_signal_statistics_on_alarm_hours(fold_data, block_size=6, n_boot=1000, seed=42):
    """Computes AUROC (with moving-block bootstrap 95% CI) and partial Spearman rho
    controlling for PCS on pooled CV persistence alarm hours (persist_mask_cv).
    """
    y_parts, pcs_parts, uqs_parts, ers_parts, acs_parts = [], [], [], [], []
    for fd in fold_data:
        ev_mask = fd["al_ev"] == 1
        nb_mask = fd["al_nb"] == 1
        if ev_mask.any():
            y_parts.append(np.ones(int(ev_mask.sum()), dtype=int))
            pcs_parts.append(fd["pcs_ev"][ev_mask])
            uqs_parts.append(fd["uqs_ev"][ev_mask])
            ers_parts.append(fd["ers_ev"][ev_mask])
            acs_parts.append(fd["acs_ev"][ev_mask])
        if nb_mask.any():
            y_parts.append(np.zeros(int(nb_mask.sum()), dtype=int))
            pcs_parts.append(fd["pcs_nb"][nb_mask])
            uqs_parts.append(fd["uqs_nb"][nb_mask])
            ers_parts.append(fd["ers_nb"][nb_mask])
            acs_parts.append(fd["acs_nb"][nb_mask])

    y_alarm = np.concatenate(y_parts)
    sigs = {
        "PCS": np.concatenate(pcs_parts),
        "UQS": np.concatenate(uqs_parts),
        "ERS": np.concatenate(ers_parts),
        "ACS": np.concatenate(acs_parts),
    }
    n_alarm = len(y_alarm)

    rng = np.random.default_rng(seed)
    n_blocks = max(1, int(np.ceil(n_alarm / block_size)))
    max_start = max(1, n_alarm - block_size + 1)

    rows = []
    pcs_vals = sigs["PCS"]
    for name, vals in sigs.items():
        auc = float(roc_auc_score(y_alarm, vals))
        boot_aucs = []
        for _ in range(n_boot):
            starts = rng.integers(0, max_start, size=n_blocks)
            idx = np.concatenate([np.arange(s, min(s + block_size, n_alarm)) for s in starts])[:n_alarm]
            if len(np.unique(y_alarm[idx])) < 2:
                continue
            boot_aucs.append(roc_auc_score(y_alarm[idx], vals[idx]))
        ci_lo = float(np.percentile(boot_aucs, 2.5))
        ci_hi = float(np.percentile(boot_aucs, 97.5))

        if name == "PCS":
            partial_rho, partial_p = None, None
        else:
            res = vals - np.poly1d(np.polyfit(pcs_vals, vals, 1))(pcs_vals)
            rho, pval = spearmanr(res, y_alarm)
            partial_rho = float(rho)
            partial_p = float(pval)

        rows.append({
            "Signal": name,
            "AUROC": round(auc, 4),
            "CI_lower": round(ci_lo, 4),
            "CI_upper": round(ci_hi, 4),
            "Partial_rho_given_PCS": round(partial_rho, 4) if partial_rho is not None else "",
            "Partial_p_value": round(partial_p, 4) if partial_p is not None else "",
            "N_alarm_hours": n_alarm,
        })

    return pd.DataFrame(rows)


def write_outputs(df_ablation, df_signals):
    ab_cols = [
        "policy", "w_pcs", "w_uqs", "w_ers", "w_acs", "action_cutoff",
        "attacks_to_action", "attacks_review_only", "attacks_lost",
        "action_fa_hours", "action_fa_events", "mean_delay_hours",
    ]
    df_ab_out = df_ablation[ab_cols]
    df_ab_out.to_csv(RESULTS_DIR / "trust_signal_ablation.csv", index=False)
    df_ab_out.to_csv(RESULTS_DIR / "acs_experiment.csv", index=False)
    df_ab_out.to_csv(CSV_TABLES_DIR / "trust_ablation.csv", index=False)
    write_table("trust_ablation", df_ab_out)

    md_ab = "\n".join([
        "**Cross-Validation Trust Signal Ablation & ACS Evaluation (Dataset 04, 5-Fold CV)**",
        "",
        "| Variant | Weights (PCS/UQS/ERS/ACS) | Cutoff | Attacks in Action | Review Only | Action FA Hours | Action FA Events | Mean Delay (h) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ] + [
        f"| {r['policy']} | {r['w_pcs']:.1f}/{r['w_uqs']:.1f}/{r['w_ers']:.1f}/{r['w_acs']:.1f} | {r['action_cutoff']:.2f} | {r['attacks_to_action']}/5 | {r['attacks_review_only']} | {r['action_fa_hours']} | {r['action_fa_events']} | {r['mean_delay_hours']:.2f} |"
        for _, r in df_ab_out.iterrows()
    ]) + "\n"
    (TABLES_DIR / "trust_ablation.md").write_text(md_ab, encoding="utf-8")

    tex_ab_rows = [
        f"{r['policy']} & {r['w_pcs']:.1f}/{r['w_uqs']:.1f}/{r['w_ers']:.1f}/{r['w_acs']:.1f} & {r['action_cutoff']:.2f} & {r['attacks_to_action']}/5 & {r['attacks_review_only']} & {r['action_fa_hours']} & {r['action_fa_events']} & {r['mean_delay_hours']:.2f} \\\\"
        for _, r in df_ab_out.iterrows()
    ]
    (TABLES_DIR / "trust_ablation.tex").write_text("\n".join(tex_ab_rows) + "\n", encoding="utf-8")
    (LATEX_DIR / "trust_ablation.tex").write_text("\n".join(tex_ab_rows) + "\n", encoding="utf-8")

    df_signals.to_csv(CSV_TABLES_DIR / "signal_auroc.csv", index=False)
    write_table("signal_auroc", df_signals)

    md_sig = "\n".join([
        "**Per-Signal Attack vs. False-Alarm Separability on CV Alarm Hours (Dataset 04)**",
        "",
        "| Signal | AUROC | 95% Block-Bootstrap CI | Partial Spearman $\\rho$ (given PCS) | $p$-value | Alarm Hours ($N$) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ] + [
        f"| {r['Signal']} | {r['AUROC']:.4f} | [{r['CI_lower']:.4f}, {r['CI_upper']:.4f}] | {r['Partial_rho_given_PCS'] if r['Partial_rho_given_PCS'] != '' else '---'} | {r['Partial_p_value'] if r['Partial_p_value'] != '' else '---'} | {r['N_alarm_hours']} |"
        for _, r in df_signals.iterrows()
    ]) + "\n"
    (TABLES_DIR / "signal_auroc.md").write_text(md_sig, encoding="utf-8")

    tex_sig_rows = [
        f"{r['Signal']} & {r['AUROC']:.4f} & [{r['CI_lower']:.4f}, {r['CI_upper']:.4f}] & {r['Partial_rho_given_PCS'] if r['Partial_rho_given_PCS'] != '' else '---'} \\\\"
        for _, r in df_signals.iterrows()
    ]
    (TABLES_DIR / "signal_auroc.tex").write_text("\n".join(tex_sig_rows) + "\n", encoding="utf-8")
    (LATEX_DIR / "signal_auroc.tex").write_text("\n".join(tex_sig_rows) + "\n", encoding="utf-8")

    payload = {
        "dataset": "BATADAL_dataset04",
        "evaluation": "5-fold leave-one-attack-event-out CV (fold-isolated ERS)",
        "official_test_used": False,
        "ablation": df_ab_out.to_dict(orient="records"),
        "signal_statistics": df_signals.to_dict(orient="records"),
    }
    (RESULTS_DIR / "trust_signal_ablation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (RESULTS_DIR / "acs_experiment.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (RESULTS_DIR / "trust_signal_ablation.md").write_text(md_ab + "\n" + md_sig, encoding="utf-8")
    (RESULTS_DIR / "acs_experiment.md").write_text(md_ab + "\n" + md_sig, encoding="utf-8")

    write_manifest(
        "trust_ablation",
        config_paths=["trust_frozen_config.json", "config/trustrisk.yaml"],
        seeds={"bootstrap_seed": 42},
        command="python experiments/run_acs_experiment.py",
    )
    write_manifest(
        "signal_auroc",
        config_paths=["trust_frozen_config.json", "config/trustrisk.yaml"],
        seeds={"bootstrap_seed": 42},
        command="python experiments/run_acs_experiment.py",
    )


def main():
    print("Running Tasks 3.5 & 3.6: Fold-Isolated CV Ablation & Per-Signal AUROC...")
    fold_data = collect_fold_signals()
    df_ab = run_ablation_cv(fold_data)
    df_sig = compute_signal_statistics_on_alarm_hours(fold_data)
    write_outputs(df_ab, df_sig)
    print("\n--- 5-Row CV Ablation ---")
    print(df_ab[["policy", "w_pcs", "w_uqs", "w_ers", "w_acs", "action_cutoff", "attacks_to_action", "action_fa_hours", "action_fa_events", "mean_delay_hours"]].to_string(index=False))
    print("\n--- Per-Signal AUROC & Partial rho (Alarm Hours) ---")
    print(df_sig.to_string(index=False))


if __name__ == "__main__":
    main()

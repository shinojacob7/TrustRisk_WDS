"""
Task 3.5: Trust Signal Contribution Ablation Study.

Evaluates the contribution of PCS, UQS and ERS using
Dataset 04 validation folds only.

The official test dataset is not used.
"""

import sys
import json
from pathlib import Path
from sklearn.metrics import roc_auc_score

import numpy as np
import pandas as pd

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

RESULTS_DIR = ROOT / "results" / "v3"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DATA_PATH = ROOT / "data" / "raw" / "BATADAL_dataset04.csv"
def build_validation_folds():
    """
    Recreate the five leave-one-attack-event-out validation folds
    used in Task 3.1.
    """
    d4 = load_series(DATA_PATH)

    names = sensor_columns(d4)
    X = d4[names].values.astype(float)
    lab = d4["ATT_FLAG"].values

    events = runs(lab == 1)
    pool = margin_free_pool(lab, margin=48)

    blocks = np.array_split(pool, len(events))

    if len(events) != 5:
        raise ValueError(
            f"Expected 5 attack events, found {len(events)}"
        )

    if len(blocks) != 5:
        raise ValueError(
            f"Expected 5 validation blocks, found {len(blocks)}"
        )

    return d4, names, X, lab, events, pool, blocks
def load_frozen_config():
    config_path = ROOT / "trust_frozen_config.json"

    if not config_path.exists():
        raise FileNotFoundError(
            f"Frozen Task 3.1 configuration not found: {config_path}"
        )

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    weights = config["trust_weights_3term"]
    bands = config["ati_bands"]

    return {
        "w_pcs": float(weights["w_pcs"]),
        "w_uqs": float(weights["w_uqs"]),
        "w_ers": float(weights["w_ers"]),
        "action_threshold": float(bands["action_threshold"]),
        "review_threshold": float(bands["review_threshold"]),
    }
def calculate_trust_scores(pcs, uqs, ers, weights, acs):
    """
    Calculate full trust, signal ablations and the candidate ACS policy.
    """
    w_pcs = weights["w_pcs"]
    w_uqs = weights["w_uqs"]
    w_ers = weights["w_ers"]

    full = (
        w_pcs * pcs
        + w_uqs * uqs
        + w_ers * ers
    )

    # Remove UQS and renormalize PCS and ERS.
    no_uqs = (
        (w_pcs / (w_pcs + w_ers)) * pcs
        + (w_ers / (w_pcs + w_ers)) * ers
    )

    # Remove ERS and renormalize PCS and UQS.
    no_ers = (
        (w_pcs / (w_pcs + w_uqs)) * pcs
        + (w_uqs / (w_pcs + w_uqs)) * uqs
    )

    # PCS-only policy.
    pcs_only = pcs

    # Add ACS with a 0.20 weight.
    acs_weight = 0.20
    with_acs = (1.0 - acs_weight) * full + acs_weight * acs

    return {
        "Full Trust": full,
        "Without UQS": no_uqs,
        "Without ERS": no_ers,
        "PCS Only": pcs_only,
        "With ACS": with_acs,
    }
def collect_fold_signals(alpha=10.0, n_top=3, q=99.0,
                         k_persist=3, n_persist=6):
    d4, names, X, lab, events, pool, blocks = build_validation_folds()

    fold_data = []

    idx = np.arange(len(lab))

    for k, (es, ee) in enumerate(events):
        vb = blocks[k]

        gap = (idx >= vb.min() - 24) & (idx <= vb.max() + 24)

        held = np.zeros(len(lab), dtype=bool)
        held[max(0, es - 48): ee + 49] = True

        train_idx = np.array([
            i for i in pool if not gap[i] and not held[i]
        ])

        det = ResidualDetector(alpha, n_top).fit(X, train_idx, names)

        thr = det.threshold(q)
        A, scores = det.score(X)

        positive_A = np.maximum(A, 0.0)
        sorted_A = np.sort(positive_A, axis=1)

        acs = np.zeros(len(A), dtype=float)

        positive_sum = positive_A.sum(axis=1)
        valid = positive_sum > 0

        acs[valid] = (
            sorted_A[valid, -1] + sorted_A[valid, -2]
        ) / positive_sum[valid]

        raw_alarms = (scores > thr).astype(int)
        alarms = persist(raw_alarms, k_persist, n_persist)

        train_att_idx = [
            i for i in np.flatnonzero(lab == 1)
            if not (es <= i <= ee)
        ]

        train_val_idx = np.concatenate([train_att_idx, train_idx])

        y_train_val = np.concatenate([
            np.ones(len(train_att_idx), dtype=int),
            np.zeros(len(train_idx), dtype=int)
        ])

        calibrator = PredictionConfidenceCalibrator().fit(
            scores[train_val_idx], y_train_val
        )

        pcs = calibrator.predict_prob(scores)

        uq = EpistemicUncertaintyQuantifier(
            n_estimators=10, block_size=24
        ).fit(X[train_idx])

        uqs = uq.compute_uqs(X)

        Z = ((X - det.mu) / det.sd)[:, det.keep]
        ers = ExplanationReliabilityEstimator().compute_ers(Z)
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

        print(
            f"Fold {k + 1}/5 computed: "
            f"held-out attack ({es}..{ee}), "
            f"held-out normal block ({len(vb)}h)"
        )

    return fold_data
def evaluate_ablation(fold_data, weights, action_threshold, review_threshold):
    results = []

    policies = [
        "Full Trust",
        "Without UQS",
        "Without ERS",
        "PCS Only",
        "With ACS",
    ]

    for policy in policies:
        lost = 0
        attacks_to_action = 0
        attacks_review_only = 0

        action_fa = 0
        review_fa = 0
        action_fa_hours = 0
        review_fa_hours = 0
        delays = []

        # Evaluate every one of the five validation folds.
        for fd in fold_data:

            attack_scores = calculate_trust_scores(
                fd["pcs_ev"],
                1.0 - fd["uqs_ev"],
                fd["ers_ev"],
                weights,
                fd["acs_ev"],
            )

            normal_scores = calculate_trust_scores(
                fd["pcs_nb"],
                1.0 - fd["uqs_nb"],
                fd["ers_nb"],
                weights,
                fd["acs_nb"],
            )

            ts_ev = attack_scores[policy]
            ts_nb = normal_scores[policy]

            # Evaluate held-out attack event.
            attack_alarms = fd["al_ev"] == 1

            act_ev = attack_alarms & (ts_ev >= action_threshold)

            rev_ev = (
                attack_alarms
                & (ts_ev >= review_threshold)
                & (ts_ev < action_threshold)
            )

            if act_ev.any():
                attacks_to_action += 1
                delays.append(int(np.argmax(act_ev)))

            elif rev_ev.any():
                attacks_review_only += 1
                delays.append(int(np.argmax(rev_ev)))

            else:
                lost += 1
                delays.append(len(ts_ev))

            # Evaluate held-out normal block.
            normal_alarms = fd["al_nb"] == 1

            act_nb = normal_alarms & (ts_nb >= action_threshold)

            rev_nb = (
                normal_alarms
                & (ts_nb >= review_threshold)
                & (ts_nb < action_threshold)
            )

            action_fa += len(runs(act_nb))
            review_fa += len(runs(rev_nb))

            action_fa_hours += int(np.sum(act_nb))
            review_fa_hours += int(np.sum(rev_nb))

        results.append({
            "policy": policy,
            "attacks_to_action": attacks_to_action,
            "attacks_review_only": attacks_review_only,
            "attacks_lost": lost,
            "action_fa_events": action_fa,
            "review_fa_events": review_fa,
            "action_fa_hours": action_fa_hours,
            "review_fa_hours": review_fa_hours,
            "mean_delay_hours": round(float(np.mean(delays)), 2),
        })

    return pd.DataFrame(results)
def calculate_signal_auroc(fold_data, signal):
    fold_aurocs = []

    for fd in fold_data:
        y_true = np.concatenate([
            np.ones(len(fd[f"{signal}_ev"])),
            np.zeros(len(fd[f"{signal}_nb"]))
        ])

        scores = np.concatenate([
            fd[f"{signal}_ev"],
            fd[f"{signal}_nb"]
        ])

        fold_aurocs.append(roc_auc_score(y_true, scores))

    return float(np.mean(fold_aurocs))


def calculate_signal_statistics(fold_data):
    from scipy.stats import spearmanr
    from sklearn.utils import resample

    signals = ["pcs", "uqs", "ers", "acs"]
    rows = []
    rng = np.random.default_rng(42)

    for signal in signals:
        fold_scores = []

        for fd in fold_data:
            y = np.concatenate([
                np.ones(len(fd[f"{signal}_ev"])),
                np.zeros(len(fd[f"{signal}_nb"]))
            ])
            scores = np.concatenate([
                fd[f"{signal}_ev"],
                fd[f"{signal}_nb"]
            ])
            fold_scores.append((y, scores))

        auc = np.mean([
            roc_auc_score(y, s) for y, s in fold_scores
        ])

        bootstrap_aucs = []
        for _ in range(2000):
            selected = rng.integers(0, len(fold_scores), len(fold_scores))
            sampled = [
                fold_scores[i] for i in selected
            ]
            y_boot = np.concatenate([x[0] for x in sampled])
            s_boot = np.concatenate([x[1] for x in sampled])
            bootstrap_aucs.append(roc_auc_score(y_boot, s_boot))

        ci_low, ci_high = np.percentile(
            bootstrap_aucs, [2.5, 97.5]
        )

        # Partial Spearman correlation controlling for PCS.
        if signal == "pcs":
            partial_rho = np.nan
        else:
            x = np.concatenate([
                np.concatenate([
                    fd[f"{signal}_ev"], fd[f"{signal}_nb"]
                ]) for fd in fold_data
            ])

            pcs = np.concatenate([
                np.concatenate([
                    fd["pcs_ev"], fd["pcs_nb"]
                ]) for fd in fold_data
            ])

            y = np.concatenate([
                np.concatenate([
                    np.ones(len(fd[f"{signal}_ev"])),
                    np.zeros(len(fd[f"{signal}_nb"]))
                ]) for fd in fold_data
            ])

            rx = pd.Series(x).rank().to_numpy()
            rp = pd.Series(pcs).rank().to_numpy()
            ry = pd.Series(y).rank().to_numpy()

            design = np.column_stack([
                np.ones(len(rp)), rp
            ])

            residual_x = rx - design @ np.linalg.lstsq(
                design, rx, rcond=None
            )[0]

            residual_y = ry - design @ np.linalg.lstsq(
                design, ry, rcond=None
            )[0]

            partial_rho = float(
                np.corrcoef(residual_x, residual_y)[0, 1]
            )
        rows.append({
            "Signal": signal.upper(),
            "AUROC": auc,
            "CI_lower": ci_low,
            "CI_upper": ci_high,
            "Partial_rho_given_PCS": partial_rho
        })

    return pd.DataFrame(rows)
def main():
    print("\nStarting Task 3.6:Attribution Concentation Study")

    # 1. Load the frozen Task 3.1 configuration.
    config = load_frozen_config()

    weights = {
        "w_pcs": config["w_pcs"],
        "w_uqs": config["w_uqs"],
        "w_ers": config["w_ers"],
    }

    print("\nFrozen trust weights:")
    print(weights)

    # 2. Recreate the five Task 3.1 validation folds.
    fold_data = collect_fold_signals()

    print("\nAll five validation folds collected.")
    signal_stats = calculate_signal_statistics(fold_data)

    auroc_results = dict(zip(
      signal_stats["Signal"],
      signal_stats["AUROC"]
   ))

    print("\nValidation AUROC Comparison:")
    for signal, auc in auroc_results.items():
      print(f"{signal}: {auc:.4f}")
    # Task 3.7: Generate signal AUROC LaTeX rows
    tables_dir = ROOT / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    tex_rows = []
    for _, row in signal_stats.iterrows():
        partial = (
            "N/A"
            if pd.isna(row["Partial_rho_given_PCS"])
            else f"{row['Partial_rho_given_PCS']:.4f}"
        )

        tex_rows.append(
            f"{row['Signal']} & "
            f"{row['AUROC']:.4f} & "
            f"{row['CI_lower']:.4f}--{row['CI_upper']:.4f} & "
            f"{partial} \\\\"
        )

    (tables_dir / "signal_auroc.tex").write_text(
        "\n".join(tex_rows) + "\n",
        encoding="utf-8"
    )
    signal_stats.to_csv(
        tables_dir / "signal_auroc.csv",
        index=False
    )
    # 3. Evaluate full trust and four ablation policies.
    results = evaluate_ablation(
        fold_data,
        weights,
        config["action_threshold"],
        config["review_threshold"],
    )

    print("\nTrust Signal Ablation Results:")
    print(results.to_string(index=False))
# 4. Save results without modifying Task 3.1 outputs.
    json_path = RESULTS_DIR / "acs_experiment.json"
    csv_path = RESULTS_DIR / "acs_experiment.csv"
    md_path = RESULTS_DIR / "acs_experiment.md"

    results.to_json(json_path, orient="records", indent=4)
    results.to_csv(csv_path, index=False)
    # Task 3.7: Generate trust ablation LaTeX and CSV outputs.
    tables_dir = ROOT / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    tex_rows = []

    for _, row in results.iterrows():
        tex_rows.append(
            f"{row['policy']} & "
            f"{row['attacks_to_action']} & "
            f"{row['attacks_review_only']} & "
            f"{row['action_fa_hours']} & "
            f"{row['action_fa_events']} & "
            f"{row['mean_delay_hours']:.2f} \\\\"
        )

    (tables_dir / "trust_ablation.tex").write_text(
        "\n".join(tex_rows) + "\n",
        encoding="utf-8"
    )

    results.to_csv(
        tables_dir / "trust_ablation.csv",
        index=False
    )
    md_text = f"""# Task 3.6: Attribution Concentration Study

    **Dataset:** BATADAL Dataset 04  
    **Evaluation:** Five-fold leave-one-attack-event-out validation  
    **Official test dataset:** Not used  
    **ACS:** Added as a candidate fourth trust signal with weight 0.20
    ## Validation AUROC Comparison

    | Trust Signal | AUROC |
    |---|---:|
    | PCS | {auroc_results["PCS"]:.4f} |
    | UQS | {auroc_results["UQS"]:.4f} |
    | ERS | {auroc_results["ERS"]:.4f} |
    | ACS | {auroc_results["ACS"]:.4f} |

    ## ACS Experiment Results

    """ + results.to_markdown(index=False)

    md_path.write_text(md_text, encoding="utf-8")
    from experiments.task37_artifacts import write_manifest

    write_manifest(
        "trust_ablation",
        config_files=["trust_frozen_config.json"]
    )
    write_manifest(
        "signal_auroc",
        config_files=["trust_frozen_config.json"]
    )

    print("\nTask 3.6 results saved:")
    print(json_path)
    print(csv_path)
    print(md_path)

if __name__ == "__main__":
    main()
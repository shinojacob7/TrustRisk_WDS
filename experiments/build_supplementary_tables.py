"""Generate six supplementary manuscript tables from saved experiment artifacts.

Outputs: Markdown, LaTeX, CSV, and a generation-provenance manifest.
The manifest documents this generation run; it is not original runtime provenance.
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata, pearsonr, t as student_t

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
LATEX = TABLES / "latex"
CSV_DIR = TABLES / "csv"
MANIFEST_DIR = RESULTS / "manifests"

SOURCES = [
    "results/v3/triage_cv_report.json",
    "results/core_triage_experiment.json",
    "results/trust_calibration.json",
    "results/risk_assets_report.csv",
    "results/wntr_benchmark_report.json",
    "config/trustrisk.yaml",
    "trust_frozen_config.json",
    "frozen_config.json",
]

def read_json(relative_path):
    path = ROOT / relative_path
    if not path.is_file():
        raise FileNotFoundError(f"Required source artifact missing: {relative_path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def require_keys(record, keys, source):
    missing = [key for key in keys if key not in record]
    if missing:
        raise ValueError(f"{source}: missing required fields: {missing}")

def latex_escape(value):
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{",
        "}": r"\}", "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in text)

def format_value(value):
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)

def render_markdown(headers, rows, caption):
    lines = [f"**{caption}**", "", "| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(format_value(row.get(h, "")) for h in headers) + " |")
    return "\n".join(lines) + "\n"


def render_latex(headers, rows):
    """Render a tabular environment without an outer table wrapper."""
    alignment = "l" + "c" * (len(headers) - 1)
    lines = [
        rf"\begin{{tabular}}{{{alignment}}}",
        r"\toprule",
        " & ".join(latex_escape(h) for h in headers) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        values = [latex_escape(format_value(row.get(h, ""))) for h in headers]
        lines.append(" & ".join(values) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def write_csv(path, headers, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

def build_tables():
    cv = read_json("results/v3/triage_cv_report.json")
    triage = read_json("results/core_triage_experiment.json")
    calibration = read_json("results/trust_calibration.json")
    wntr = read_json("results/wntr_benchmark_report.json")

    # 1. Dataset 04 cross-validation configuration and Policy 3 cutoff sweep.
    chosen = cv["chosen_configuration"]
    metrics = chosen["validation_metrics"]
    cv_rows = []
    for item in cv["policy3_results"]:
        require_keys(item, [
            "pcs_cutoff", "attacks_in_action",
            "attacks_in_review_only", "attacks_lost",
            "action_fa_hours", "action_fa_events", "mean_delay_hours"
        ], "triage_cv_report.json / policy3_results")
        cv_rows.append({
            "Evaluation": "Policy 3 cutoff",
            "PCS cutoff": item["pcs_cutoff"],
            "PCS weight": "-",
            "UQS weight": "—",
            "ERS weight": "—",
            "Action cutoff": "—",
            "Attacks preserved": (
                item["attacks_in_action"] + item["attacks_in_review_only"]
            ),
            "Attacks in Action": f"{item['attacks_in_action']}/5",
            "Attacks lost": item["attacks_lost"],
            "Action FA hours": item["action_fa_hours"],
            "Action FA events": item["action_fa_events"],
            "Mean delay (h)": item["mean_delay_hours"],
        })
    cv_rows.append({
        "Evaluation": "Selected Policy 4",
        "PCS cutoff": "—",
        "PCS weight": chosen["w_pcs"],
        "UQS weight": chosen["w_uqs"],
        "ERS weight": chosen["w_ers"],
        "Action cutoff": chosen["action_cutoff"],
        "Attacks preserved": (
            metrics["attacks_in_action"] + metrics["attacks_in_review_only"]
        ),
        "Attacks in Action": f"{metrics['attacks_in_action']}/5",
        "Attacks lost": metrics.get("attacks_lost", 0),
        "Action FA hours": metrics["action_fa_hours"],
        "Action FA events": metrics["action_fa_events"],
        "Mean delay (h)": metrics["mean_delay_hours"],
    })

    # 2. Official BATADAL test-set triage policies and bootstrap intervals.
    test_rows = []
    for item in triage["headline_policies"]:
        require_keys(item, [
            "Policy", "attacks_preserved", "attacks_action",
            "attacks_review_only", "attacks_lost", "action_fa_hours",
            "unnecessary_responses", "review_fa_events", "mean_delay_hours", "bootstrap_ci"
        ], "core_triage_experiment.json / headline_policies")
        ci = item["bootstrap_ci"]
        fa_ci = ci.get("unnecessary_responses_95ci", ["", ""])
        delay_ci = ci.get("mean_delay_hours_95ci", ["", ""])
        test_rows.append({
            "Policy": item["Policy"],
            "Attacks preserved": item["attacks_preserved"],
            "Action attacks": item["attacks_action"],
            "Review attacks": item["attacks_review_only"],
            "Attacks lost": item["attacks_lost"],
            "Action FA hours": item["action_fa_hours"],
            "Action FA events": item["unnecessary_responses"],
            "Action FA 95% CI": f"[{fa_ci[0]}, {fa_ci[1]}]",
            "Review FA events": item["review_fa_events"],
            "Mean delay (h)": item["mean_delay_hours"],
            "Delay 95% CI": f"[{delay_ci[0]}, {delay_ci[1]}]",
        })

    # 3. Cross-validation 5-row trust signal ablation (from run_acs_experiment.py).
    sig_ab = read_json("results/v3/trust_signal_ablation.json")
    ablation_rows = []
    for item in sig_ab["ablation"]:
        ablation_rows.append({
            "Variant": item["policy"],
            "Weights (PCS/UQS/ERS/ACS)": f"{item['w_pcs']:.1f}/{item['w_uqs']:.1f}/{item['w_ers']:.1f}/{item['w_acs']:.1f}",
            "Cutoff": item["action_cutoff"],
            "Attacks in Action": f"{item['attacks_to_action']}/5",
            "Review only": item["attacks_review_only"],
            "Action FA hours": item["action_fa_hours"],
            "Action FA events": item["action_fa_events"],
            "Mean delay (h)": item["mean_delay_hours"],
        })

    # 4. Per-signal AUROC and partial Spearman rho given PCS on CV alarm hours.
    signal_rows = []
    for item in sig_ab["signal_statistics"]:
        signal_rows.append({
            "Signal": item["Signal"],
            "AUROC": item["AUROC"],
            "95% CI": f"[{item['CI_lower']:.4f}, {item['CI_upper']:.4f}]",
            "Partial rho (given PCS)": item["Partial_rho_given_PCS"] if item["Partial_rho_given_PCS"] != "" else "—",
            "N alarm hours": item["N_alarm_hours"],
        })

    # 5. Recompute hydraulic associations from converged assets.
    risk_path = ROOT / "results/risk_assets_report.csv"
    if not risk_path.is_file():
        raise FileNotFoundError("Required source artifact missing: results/risk_assets_report.csv")
    risk = pd.read_csv(risk_path)
    required = [
        "Converged", "Structural_Criticality", "MDCI",
        "Base_Risk", "ISS", "Affected_Nodes"
    ]
    missing = [column for column in required if column not in risk.columns]
    if missing:
        raise ValueError(f"risk_assets_report.csv: missing columns: {missing}")

    valid = risk.loc[risk["Converged"].eq(True)].dropna(subset=required[1:]).copy()
    if len(valid) < 3:
        raise ValueError(f"Insufficient valid converged risk rows: n={len(valid)}")

    def correlation(x, y):
        result = spearmanr(x, y)
        return float(result.statistic), float(result.pvalue)
    def partial_spearman(x, y, control):
        """Partial Spearman correlation controlling for one variable."""
        x_rank = rankdata(x)
        y_rank = rankdata(y)
        control_rank = rankdata(control)

        design = np.column_stack([
            np.ones(len(control_rank)),
            control_rank
        ])

        x_residual = x_rank - design @ np.linalg.lstsq(
            design, x_rank, rcond=None
        )[0]

        y_residual = y_rank - design @ np.linalg.lstsq(
            design, y_rank, rcond=None
        )[0]

        rho = float(pearsonr(x_residual, y_residual).statistic)

        degrees_of_freedom = len(x) - 3
        if degrees_of_freedom <= 0:
            raise ValueError("Insufficient observations for partial correlation")

        t_statistic = rho * np.sqrt(
            degrees_of_freedom / (1 - rho**2)
        )

        p_value = float(
            2 * student_t.sf(abs(t_statistic), degrees_of_freedom)
        )

        return rho, p_value

    rho, p = correlation(valid["ISS"], valid["Affected_Nodes"])
    risk_rows = [{
        "Association": "ISS vs Affected Nodes",
        "n": len(valid), "Spearman rho": rho, "p-value": p,
        "Interpretation": "Hydraulic impact association",
    }]

    rho, p = correlation(valid["Base_Risk"], valid["Affected_Nodes"])
    risk_rows.append({
        "Association": "Base Risk vs Affected Nodes",
        "n": len(valid), "Spearman rho": rho, "p-value": p,
        "Interpretation": "Not independent: ISS contributes to Base Risk",
    })

    rho, p = partial_spearman(
        valid["Base_Risk"],
        valid["Affected_Nodes"],
        valid["ISS"]
    )

    risk_rows.append({
        "Association": "Base Risk partial Spearman vs Affected Nodes (controlling for ISS)",
        "n": len(valid),
        "Spearman rho": rho,
        "p-value": p,
        "Interpretation": "Partial Spearman association controlling for ISS",
    })

    for column, label in [
        ("Structural_Criticality", "Structural Criticality vs ISS"),
        ("MDCI", "MDCI vs ISS"),
    ]:
        rho, p = correlation(valid[column], valid["ISS"])
        risk_rows.append({
            "Association": label,
            "n": len(valid), "Spearman rho": rho, "p-value": p,
            "Interpretation": "Association with simulated hydraulic impact",
        })

    # 6. Synthetic WNTR stress test; retain synthetic-benchmark context.
    wntr_rows = []
    for item in wntr["policies"]:
        require_keys(item, [
            "policy", "attacks_reaching_action", "attacks_review_only",
            "attacks_lost", "action_fa_hours", "action_fa_events",
            "review_fa_events", "mean_delay_hours"
        ], "wntr_benchmark_report.json / policies")

        total_attacks = wntr["attack_events"]
        preserved = total_attacks - item["attacks_lost"]

        wntr_rows.append({
            "Policy": item["policy"],
            "Attacks preserved": f"{preserved}/{total_attacks}",
            "Attacks in Action": item["attacks_reaching_action"],
            "Attacks Review-only": item["attacks_review_only"],
            "Attacks lost": item["attacks_lost"],
            "Action FA hours": item["action_fa_hours"],
            "Action FA events": item["action_fa_events"],
            "Review FA events": item["review_fa_events"],
            "Mean delay (h)": item["mean_delay_hours"],
        })
    return {
        "triage_cv": (
            "Dataset 04 Trust-Gated Triage Cross-Validation",
            "tab:triage_cv",
            list(cv_rows[0].keys()), cv_rows,
        ),
        "triage_test": (
            "Official BATADAL Test-Set Trust-Gated Alert Triage Results",
            "tab:triage_test",
            list(test_rows[0].keys()), test_rows,
        ),
        "trust_ablation": (
            "Cross-Validation Trust Signal Ablation & ACS Evaluation (Dataset 04, 5-Fold CV)",
            "tab:trust_ablation",
            list(ablation_rows[0].keys()), ablation_rows,
        ),
        "signal_auroc": (
            "Per-Signal Attack vs. False-Alarm Separability on CV Alarm Hours (Dataset 04)",
            "tab:signal_auroc",
            list(signal_rows[0].keys()), signal_rows,
        ),
        "risk_validation": (
            "Hydraulic Consequence and Risk Validation on Converged Assets",
            "tab:risk_validation",
            list(risk_rows[0].keys()), risk_rows,
        ),
        "wntr_stress": (
            "Synthetic WNTR C-Town Stress-Test Triage Results",
            "tab:wntr_stress",
            list(wntr_rows[0].keys()), wntr_rows,
        ),
    }

def main():
    for directory in (TABLES, LATEX, CSV_DIR, MANIFEST_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    tables = build_tables()
    generated = []

    for name, (caption, label, headers, rows) in tables.items():
        outputs = {
            TABLES / f"{name}.md": render_markdown(headers, rows, caption),
            TABLES / f"{name}.tex": render_latex(headers, rows),
        }
        for path, content in outputs.items():
            path.write_text(content, encoding="utf-8")
            generated.append(path)

        csv_path = CSV_DIR / f"{name}.csv"
        write_csv(csv_path, headers, rows)
        generated.append(csv_path)

    source_hashes = {
        relative: sha256(ROOT / relative)
        for relative in SOURCES
    }
    output_hashes = {
        path.relative_to(ROOT).as_posix(): sha256(path)
        for path in generated
    }

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT,
            capture_output=True, text=True, check=True
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = None

    try:
        git_status = subprocess.run(
            ["git", "status", "--short"], cwd=ROOT,
            capture_output=True, text=True, check=True
        ).stdout.splitlines()
    except (subprocess.CalledProcessError, FileNotFoundError):
        git_status = None

    manifest = {
        "manifest_type": "supplementary_table_generation",
        "provenance_scope": (
            "Records this table-generation run only. It does not establish "
            "original experiment-time provenance or fresh-clone reproduction."
        ),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "experiments/build_supplementary_tables.py",
        "command": "python experiments/build_supplementary_tables.py",
        "git_commit": commit,
        "git_status_at_generation": git_status,
        "python_version": sys.version,
        "source_artifact_sha256": source_hashes,
        "output_artifact_sha256": output_hashes,
        "seed_metadata": (
            "Not recorded in these source artifacts; no seed values inferred."
        ),
        "tables_generated": list(tables.keys()),
        "formats": ["Markdown", "LaTeX", "CSV"],
        "risk_validation_n_converged_assets": len(
            pd.read_csv(ROOT / "results/risk_assets_report.csv").loc[
                lambda frame: frame["Converged"].eq(True)
            ]
        ),
    }

    manifest_path = MANIFEST_DIR / "supplementary_tables_generation.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Generated {len(tables)} supplementary tables in Markdown, LaTeX, and CSV.")
    print(f"Output files: {len(generated)}")
    print(f"Manifest: {manifest_path.relative_to(ROOT)}")
    print("Note: manifest records this generation run, not original experiment runtime.")

if __name__ == "__main__":
    main()

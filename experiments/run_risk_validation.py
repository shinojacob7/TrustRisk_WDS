"""Task 3.7: Risk validation correlations and reproducibility artifacts."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata
from scipy.stats import pearsonr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.task37_artifacts import write_manifest


def partial_spearman(x, y, control):
    """Partial Spearman correlation controlling for ISS."""
    x_rank = rankdata(x)
    y_rank = rankdata(y)
    c_rank = rankdata(control)

    design = np.column_stack([np.ones(len(c_rank)), c_rank])
    rx = x_rank - design @ np.linalg.lstsq(design, x_rank, rcond=None)[0]
    ry = y_rank - design @ np.linalg.lstsq(design, y_rank, rcond=None)[0]

    return float(pearsonr(rx, ry).statistic)


def main():
    source = ROOT / "results" / "risk_assets_report.csv"
    df = pd.read_csv(source)

    columns = [
        "ISS",
        "Structural_Criticality",
        "Operational_Criticality",
        "Base_Risk",
        "Affected_Nodes",
    ]
    data = df[columns].dropna()

    signals = [
        ("Structural", "Structural_Criticality"),
        ("Design-rating", "Operational_Criticality"),
        ("ISS", "ISS"),
        ("Composite", "Base_Risk"),
    ]

    rows = []
    for label, column in signals:
        rho, p_value = spearmanr(data[column], data["Affected_Nodes"])

        partial = (
            np.nan
            if column == "ISS"
            else partial_spearman(
                data[column],
                data["Affected_Nodes"],
                data["ISS"],
            )
        )

        rows.append({
            "Signal": label,
            "Spearman_rho": float(rho),
            "p_value": float(p_value),
            "Partial_rho_given_ISS": partial,
            "n": len(data),
        })

    output = pd.DataFrame(rows)

    results_dir = ROOT / "results"
    tables_dir = results_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    output.to_csv(results_dir / "risk_validation.csv", index=False)
    output.to_json(
        results_dir / "risk_validation.json",
        orient="records",
        indent=2,
    )

    tex_rows = []
    for _, row in output.iterrows():
        partial = (
            "--"
            if pd.isna(row["Partial_rho_given_ISS"])
            else f"{row['Partial_rho_given_ISS']:.4f}"
        )
        tex_rows.append(
            f"{row['Signal']} & "
            f"{row['Spearman_rho']:.4f} & "
            f"{row['p_value']:.4g} & "
            f"{partial} \\\\"
        )

    (tables_dir / "risk_validation.tex").write_text(
        "\n".join(tex_rows) + "\n",
        encoding="utf-8",
    )

    print(output.to_string(index=False))
    print("Saved risk_validation.csv, risk_validation.json and risk_validation.tex")

    write_manifest(
        "risk_validation",
        config_files=["config/trustrisk.yaml"],
    )


if __name__ == "__main__":
    main()
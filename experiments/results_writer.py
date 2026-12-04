import json
import hashlib
import subprocess
from datetime import datetime
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"
MANIFESTS_DIR = ROOT / "results" / "manifests"

def get_commit_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"

def write_table(name, df):
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = TABLES_DIR / f"{name}.csv"
    df.to_csv(csv_path, index=False)
    
    tex_path = TABLES_DIR / f"{name}.tex"
    with open(tex_path, "w") as f:
        f.write("% " + " & ".join(df.columns) + " \\\\\n")
        f.write("\\midrule\n")
        for _, row in df.iterrows():
            f.write(" & ".join(str(v) for v in row.values) + " \\\\\n")

def write_manifest(run_name, config_paths, seeds, command):
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    checksums = {}
    for p in config_paths:
        p_path = ROOT / p
        if p_path.exists():
            checksums[str(p)] = hashlib.sha256(p_path.read_bytes()).hexdigest()[:16]
            
    manifest = {
        "run_name": run_name,
        "commit": get_commit_hash(),
        "date": datetime.now().isoformat(),
        "config_checksums": checksums,
        "seeds": seeds,
        "command": command,
    }
    with open(MANIFESTS_DIR / f"{run_name}.json", "w") as f:
        json.dump(manifest, f, indent=2)
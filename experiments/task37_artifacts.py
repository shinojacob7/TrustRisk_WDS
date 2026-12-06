import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def write_manifest(run_name, config_files=None, random_seeds=None):
    manifest_dir = ROOT / "results" / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    checksums = {}
    for item in config_files or []:
        path = ROOT / item
        if path.exists():
            checksums[str(path.relative_to(ROOT))] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        commit = "unavailable"

    manifest = {
        "run_name": run_name,
        "commit_hash": commit,
        "config_sha256": checksums,
        "random_seeds": random_seeds or [],
        "date": datetime.now().astimezone().isoformat(),
        "command": " ".join(sys.argv)
    }

    output = manifest_dir / f"{run_name}.json"
    output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Manifest saved: {output}")

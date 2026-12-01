"""Capture real local checks with exit codes; never infer skipped checks passed."""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
from datetime import datetime, timezone


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="outputs/validation")
    a = p.parse_args()
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    checks = [("unit", ["-m", "pytest", "tests", "-q"]),
              ("contact_physics", ["scripts/test_tactile_physics.py"]),
              ("libero_smoke", ["scripts/smoke_libero.py"]),
              ("doctor", ["scripts/doctor.py"]),
              ("sft_config", ["scripts/train.py", "--stage", "sft", "--world-size", "8", "--allow-provisional", "--write-only"]),
              ("dpo_config", ["scripts/train.py", "--stage", "dpo", "--pairs", "2400", "--world-size", "8", "--allow-provisional", "--write-only"])]
    report = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
              "platform": platform.platform(), "checks": []}
    for name, command in checks:
        process = subprocess.run([sys.executable] + command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (out / (name + ".log")).write_bytes(process.stdout)
        record = {"name": name, "arguments": command, "exit_code": process.returncode}
        report["checks"].append(record)
        print(json.dumps(record), flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    # This diagnostic intentionally runs independent checks after smoke failure.
    # It is NOT the stage acceptance driver; use run_stages.sh on the server.
    return int(any(r["exit_code"] != 0 for r in report["checks"]))


if __name__ == "__main__":
    raise SystemExit(main())

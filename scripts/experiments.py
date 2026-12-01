"""Run an actual checkpoint matrix; no synthetic result rows."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from vtla.metrics import episode_metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoints", required=True, help="JSON method -> checkpoint map")
    p.add_argument("--trials", type=int, default=50)
    p.add_argument("--output", default="outputs/experiments")
    a = p.parse_args()
    if a.trials < 1:
        p.error("positive trials required")
    checkpoints = json.loads(Path(a.checkpoints).read_text())
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    summary = []
    for method, checkpoint in checkpoints.items():
        if method not in ("vla", "tla", "vtla_sft", "vtla_dpo1000", "vtla_dpo2400"):
            raise ValueError("Unsupported method; DP requires official baseline integration")
        modality = method if method in ("vla", "tla") else "vtla"
        for shape in ("square", "triangle", "hexagon", "pentagon", "round"):
            for clearance in ([.6, 1., 1.6, 2.] if shape == "square" else [.6]):
                records = []
                for seed in range(a.trials):
                    result_file = out / ("%s_%s_%s_%d.json" % (method, shape, clearance, seed))
                    source_flag = "--model-url" if checkpoint.startswith("http://") else "--checkpoint"
                    subprocess.run([sys.executable, "scripts/infer.py", source_flag, checkpoint,
                                    "--modality", modality, "--shape", shape, "--clearance", str(clearance),
                                    "--seed", str(seed), "--output", str(result_file)], check=True)
                    records.append(json.loads(result_file.read_text()))
                summary.append({"method": method, "shape": shape, "clearance_mm": clearance,
                                **episode_metrics(records)})
                (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

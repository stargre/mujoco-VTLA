"""Dataset action evaluation using actual checkpoint predictions."""
import argparse
import json
from pathlib import Path
from vtla.model import QwenPolicy
from vtla.actions import ActionCodec
from vtla.data import validate_sample, load_observation
from vtla.metrics import action_metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--split", choices=["id_test", "ood_test"], required=True)
    p.add_argument("--modality", choices=["vtla", "vla", "tla"], default="vtla")
    p.add_argument("--tolerance", nargs=3, type=float, required=True, metavar=("MM", "MM", "DEG"))
    p.add_argument("--output", default="outputs/evaluation.json")
    a = p.parse_args()
    model = QwenPolicy(a.checkpoint, a.modality); codec = ActionCodec()
    predictions, targets, failures = [], [], []
    for path in sorted(Path(a.raw).glob("*/sample.json")):
        r = validate_sample(path.parent)
        if r["split"] != a.split:
            continue
        text = model.generate(load_observation(path.parent))
        try:
            action = codec.decode(text)
        except (ValueError, TypeError, OverflowError):
            failures.append({"id": r["id"], "prediction": text}); continue
        predictions.append(action.array()); targets.append(r["action_mm_mm_deg"])
    result = action_metrics(predictions, targets, a.tolerance) if predictions else {"n": 0}
    total = len(predictions) + len(failures)
    if total == 0:
        raise ValueError("No evaluation samples")
    result.update(invalid_predictions=failures, total=total, valid_fraction=len(predictions)/total,
                  gcr_direction_all_pct=result.get("gcr_direction_pct", 0)*len(predictions)/total,
                  l1_denominator="valid predictions only", checkpoint=a.checkpoint, split=a.split)
    out = Path(a.output); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()

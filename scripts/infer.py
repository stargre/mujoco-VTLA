"""Sensor-only model loop. Invalid prediction ends trial, never expert repair."""
import argparse
import json
from pathlib import Path
from vtla.model import QwenPolicy
from vtla.actions import ActionCodec
from vtla.insertion_env import InsertionEnv


def main():
    p = argparse.ArgumentParser()
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", help="Only for a separately validated combined environment")
    source.add_argument("--model-url", help="Preferred: localhost vtla-train sensor bridge")
    p.add_argument("--shape", default="square", choices=["square", "triangle", "hexagon", "pentagon", "round"])
    p.add_argument("--clearance", default=.6, type=float)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--modality", default="vtla", choices=["vtla", "vla", "tla"])
    p.add_argument("--output", default="outputs/rollout.json")
    a = p.parse_args()
    if a.model_url:
        from vtla.bridge import RemotePolicy
        model = RemotePolicy(a.model_url)
    else:
        model = QwenPolicy(a.checkpoint, a.modality)
    env = InsertionEnv(a.shape, a.clearance, a.seed)
    records = []; success = False
    try:
        for _ in range(15):
            observation, evaluation = env.attempt()
            record = {"evaluation": evaluation}
            records.append(record)
            if evaluation["success"]:
                success = True; break
            # Evaluation truth is never included in observation or policy call.
            text = model.generate(observation)
            record["prediction"] = text
            try:
                action = ActionCodec().decode(text)
            except (ValueError, TypeError, OverflowError) as exc:
                record["failure"] = "invalid_prediction: " + str(exc); break
            env.correct(action)
    finally:
        env.close()
        out = Path(a.output); out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"success": success, "attempts": len(records), "records": records,
                                   "seed": a.seed, "checkpoint": a.checkpoint}, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()

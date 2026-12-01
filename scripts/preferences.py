"""Two stochastic SFT generations, truth-distance ranking; no fabricated responses."""
import argparse
import json
from pathlib import Path
import numpy as np
from vtla.model import QwenPolicy
from vtla.actions import ActionCodec
from vtla.data import load_observation, validate_sample


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--dataset-dir", default="data/train")
    p.add_argument("--count", type=int, choices=[1000, 2400], default=1000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    import torch
    torch.manual_seed(a.seed)
    model = QwenPolicy(a.checkpoint); codec = ActionCodec()
    # Use exported records to guarantee identical prompts and image order for SFT/DPO.
    from vtla.vgte import prompt
    pairs = []; audit = []
    for path in sorted(Path(a.raw).glob("*/sample.json")):
        r = validate_sample(path.parent)
        if r["split"] != "train":
            continue
        obs = load_observation(path.parent)
        responses = [model.generate(obs, temperature=t) for t in (.7, 1.0)]
        try:
            candidates = [codec.decode(text).array() for text in responses]
        except (ValueError, TypeError, OverflowError):
            audit.append({"id": r["id"], "status": "invalid_generation", "responses": responses}); continue
        # Unit-normalized L1 is an explicit assumption, since ranking metric is not published.
        errors = [float(np.mean(np.abs(v - r["action_mm_mm_deg"]) / [1, 1, 1.5])) for v in candidates]
        if abs(errors[0] - errors[1]) < 1e-12:
            audit.append({"id": r["id"], "status": "tie"}); continue
        chosen = int(errors[1] < errors[0]); rejected = 1 - chosen
        media = Path(a.dataset_dir).resolve() / "images" / r["id"]
        images = [str(media / name) for name in ("left.png", "right.png", "wrist.png")]
        if not all(Path(im).exists() for im in images):
            raise FileNotFoundError("Run prepare_data.py first")
        pairs.append({"messages": [{"role": "user", "content": prompt(obs.instruction, obs.shape)}],
                      "chosen": {"role": "assistant", "content": responses[chosen]},
                      "rejected": {"role": "assistant", "content": responses[rejected]}, "images": images})
        audit.append({"id": r["id"], "status": "paired", "errors": errors})
        if len(pairs) == a.count:
            break
    out = Path(a.dataset_dir)
    (out / "preference_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf8")
    if len(pairs) < a.count:
        raise RuntimeError("Only %d valid pairs; need %d. Collect more TRAIN samples." % (len(pairs), a.count))
    filename = "dpo%d.json" % a.count
    (out / filename).write_text(json.dumps(pairs, indent=2), encoding="utf8")
    index_path = out / "dataset_info.json"
    index = json.loads(index_path.read_text())
    index["vtla_dpo%d" % a.count] = {"file_name": filename, "formatting": "sharegpt", "ranking": True,
        "columns": {"messages": "messages", "images": "images", "chosen": "chosen", "rejected": "rejected"},
        "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant"}}
    index_path.write_text(json.dumps(index, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()

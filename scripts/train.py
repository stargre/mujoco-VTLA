"""LLaMA-Factory launcher with effective batch preservation and debug separation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import yaml


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["sft", "dpo"], required=True)
    p.add_argument("--world-size", type=int, default=1)
    p.add_argument("--pairs", type=int, choices=[1000, 2400], default=1000)
    p.add_argument("--debug-lora", action="store_true")
    p.add_argument("--resume")
    p.add_argument("--allow-provisional", action="store_true")
    p.add_argument("--write-only", action="store_true")
    a = p.parse_args()
    if not a.allow_provisional:
        p.error("Paper action serialization/optical sensor remain unresolved; use --allow-provisional for adaptation runs")
    cfg = yaml.safe_load(Path("configs/" + a.stage + ".yaml").read_text())
    batch = 64 if a.stage == "sft" else 32
    if a.world_size < 1 or batch % a.world_size:
        p.error("world-size must divide effective batch")
    cfg["gradient_accumulation_steps"] = batch // a.world_size
    if a.stage == "dpo":
        cfg.update(dataset="vtla_dpo%d" % a.pairs, output_dir="checkpoints/dpo%d" % a.pairs)
    if a.debug_lora:
        cfg.update(finetuning_type="lora", lora_rank=8, lora_target="all", num_train_epochs=1,
                   output_dir="checkpoints/debug-" + a.stage)
    if a.resume:
        cfg["resume_from_checkpoint"] = a.resume
    out = Path("outputs/train"); out.mkdir(parents=True, exist_ok=True)
    generated = out / (a.stage + "-resolved.yaml")
    generated.write_text(yaml.safe_dump(cfg), encoding="utf8")
    (out / (a.stage + "-provenance.json")).write_text(json.dumps({"effective_batch": batch,
        "debug": a.debug_lora, "paper_equivalence": False, "assumptions": ["standard DPO beta=0.1",
        "cosine schedule/warmup=0.1", "assistant-only NTP", "decimal JSON actions mm/mm/rad"]}, indent=2))
    if a.write_only:
        return
    env = os.environ.copy()
    env.update(FORCE_TORCHRUN="1", NPROC_PER_NODE=str(a.world_size))
    with (out / (a.stage + ".log")).open("w", encoding="utf8") as log:
        process = subprocess.Popen(["llamafactory-cli", "train", str(generated.resolve())],
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        for line in process.stdout:
            print(line, end="", flush=True); log.write(line); log.flush()
        raise SystemExit(process.wait())


if __name__ == "__main__":
    main()

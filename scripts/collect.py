import argparse
import json
from pathlib import Path
import numpy as np
from vtla.actions import label, Action
from vtla.insertion_env import InsertionEnv
from vtla.data import save_sample


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=100, choices=[100, 1000, 28000])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default="data/raw")
    p.add_argument("--allow-intermediate-tactile", action="store_true")
    args = p.parse_args()
    if not args.allow_intermediate_tactile:
        p.error("Current renderer is intermediate. Explicit --allow-intermediate-tactile required.")
    gate = Path("outputs/stage3/result.json")
    if not gate.exists() or json.loads(gate.read_text())["status"] != "passed":
        p.error("Run Stage 3 smoke test successfully before collection")
    if args.count > 100:
        from vtla.data import validate_sample
        existing = list(Path(args.output).glob("*/sample.json"))
        for sample in existing:
            validate_sample(sample.parent)
        required = 100 if args.count == 1000 else 1000
        if len(existing) < required:
            p.error("Validate %d samples before scaling" % required)
    rng = np.random.RandomState(args.seed)
    produced = 0; episode = 0
    while produced < args.count:
        shape = ["square", "triangle", "hexagon", "pentagon", "round"][episode % 5]
        clearance = float(rng.choice([.6, 1.0, 1.6, 2.0]))
        seed = int(rng.randint(2**30))
        env = InsertionEnv(shape, clearance, seed)
        try:
            for attempt in range(15):
                observation, state = env.attempt()
                if state["success"]:
                    break
                if state["collision"]:
                    action = label(state["error_mm_deg"], clearance)
                    episode_id = "seed%d_ep%d" % (args.seed, episode)
                    save_sample(args.output, "%s_a%d" % (episode_id, attempt), episode_id, observation, action,
                                {"seed": seed, "clearance_mm": clearance, "state": state,
                                 "randomization": env.randomization, "tactile_backend": "intermediate_contact_heightfield"})
                    produced += 1
                    if produced >= args.count:
                        break
                # Random strategy, not oracle correction or skill selection.
                env.correct(Action(*rng.uniform([-1, -1, -1.5], [1, 1, 1.5])))
        finally:
            env.close()
        episode += 1
        if episode > args.count * 10:
            raise RuntimeError("Too few valid contact samples; inspect grasp/contact setup")
        print(json.dumps({"valid_samples": produced, "episodes": episode}), flush=True)


if __name__ == "__main__":
    main()

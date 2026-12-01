"""Stage 3 contact/grasp diagnostics; this is not model success evaluation."""
import json
from pathlib import Path
from vtla.insertion_env import InsertionEnv
from vtla.tactile import mujoco_contacts


def main():
    out = Path("outputs/stage3"); out.mkdir(parents=True, exist_ok=True)
    cases = []
    for shape in ("square", "triangle", "pentagon", "hexagon", "round"):
        env = InsertionEnv(shape, .6, 0)
        try:
            observation, state = env.attempt()
            model, data = env.raw
            forces = [sum(c.force_n for c in mujoco_contacts(model, data, name, (0, 2))) for name in env.pad_names]
            assert len(observation.left) == len(observation.right) == len(observation.timestamps) == 4
            assert state["held_distance_m"] < .03, "Peg grasp lost"
            assert min(forces) > 0, "Both fingerpads must physically contact peg"
            observation.wrist.save(out / (shape + ".png"))
            cases.append({"shape": shape, "state": state, "fingerpad_forces_n": forces})
        finally:
            env.close()
    (out / "result.json").write_text(json.dumps({"status": "passed", "cases": cases}, indent=2))


if __name__ == "__main__":
    main()

import json
import traceback
from pathlib import Path
import numpy as np
from PIL import Image
from vtla.libero_env import LiberoEnv


def main():
    out = Path("outputs/stage1"); out.mkdir(parents=True, exist_ok=True)
    env = None
    result = {"stage": 1, "status": "failed"}
    try:
        env = LiberoEnv()
        initial = np.array(env.obs["robot0_eye_in_hand_image"])
        for _ in range(20):
            env.step(np.zeros(7))
        final = np.array(env.obs["robot0_eye_in_hand_image"])
        for name, frame in [("initial", initial), ("final", final)]:
            assert frame.shape == (128, 128, 3) and np.isfinite(frame).all()
            Image.fromarray(frame[::-1].astype("uint8")).save(out / (name + ".png"))
        result.update(status="passed", steps=20, task=env.task.name,
                      episode_success=bool(env.env.check_success()))
    except Exception:
        result["traceback"] = traceback.format_exc()
    finally:
        if env is not None:
            env.close()
        (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())

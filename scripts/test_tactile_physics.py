"""Physical contact probe: absent/center/off-center/stronger loading."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
import mujoco
from vtla.tactile import ContactRenderer, mujoco_contacts


def main():
    out = Path("outputs/stage2"); out.mkdir(parents=True, exist_ok=True)
    renderer = ContactRenderer()
    results = []
    for name, x, load in [("no_contact", 0, 0), ("center", 0, 1), ("offset", .004, 1), ("strong", 0, 3)]:
        xml = '<mujoco><option gravity="0 0 0"/><worldbody><geom name="pad" type="box" size=".02 .02 .001"/><body pos="%s 0 .004"><joint type="slide" axis="0 0 1"/><geom type="sphere" size=".003" mass=".01"/></body></worldbody></mujoco>' % x
        m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
        d.qpos[0] = .01 if load == 0 else -.0001
        for _ in range(1000):
            d.qfrc_applied[0] = -load
            mujoco.mj_step(m, d)
        contacts = mujoco_contacts(m, d, "pad")
        frame, depth = renderer.render(contacts)
        Image.fromarray(frame).save(out / (name + ".png"))
        results.append({"name": name, "force_n": sum(c.force_n for c in contacts),
                        "max_depth_m": float(depth.max()),
                        "centroid_x_m": float(sum(c.u_m*c.force_n for c in contacts) / max(1e-12, sum(c.force_n for c in contacts)))})
    assert results[0]["force_n"] == 0
    assert results[3]["force_n"] > results[1]["force_n"] > 0
    assert results[3]["max_depth_m"] > results[1]["max_depth_m"] > 0
    assert results[2]["centroid_x_m"] > .002
    result = {"status": "passed", "backend": "intermediate_contact_heightfield", "cases": results}
    (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

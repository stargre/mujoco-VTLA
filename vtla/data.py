"""Raw samples, checksums, grouped shape-disjoint splits, LLaMA-Factory export."""
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .actions import Action, ActionCodec
from .vgte import mosaic, prompt
from .insertion_env import Observation

ID_SHAPES = {"square", "triangle", "hexagon"}
OOD_SHAPES = {"pentagon", "round"}


def split_for(shape, episode_id):
    if shape in OOD_SHAPES:
        return "ood_test"
    if shape not in ID_SHAPES:
        raise ValueError("Unknown shape")
    # Whole episode shares a split: adjacent temporal samples cannot leak.
    return "id_test" if int(hashlib.sha256(episode_id.encode()).hexdigest()[:8], 16) % 4 == 0 else "train"


def save_sample(root, sample_id, episode_id, obs, action, metadata):
    folder = Path(root) / sample_id
    folder.mkdir(parents=True, exist_ok=False)
    filenames = ["wrist.png"]
    obs.wrist.save(folder / filenames[0])
    for side, frames in [("left", obs.left), ("right", obs.right)]:
        for i, frame in enumerate(frames):
            name = "%s_%d.png" % (side, i)
            Image.fromarray(frame).save(folder / name); filenames.append(name)
    record = {"schema": 1, "id": sample_id, "episode_id": episode_id, "shape": obs.shape,
              "instruction": obs.instruction, "timestamps_s": list(obs.timestamps),
              "action_mm_mm_deg": action.array().tolist(), "split": split_for(obs.shape, episode_id),
              "metadata": metadata, "sha256": {f: hashlib.sha256((folder / f).read_bytes()).hexdigest() for f in filenames}}
    (folder / "sample.json").write_text(json.dumps(record, indent=2), encoding="utf8")
    validate_sample(folder)
    return record


def validate_sample(folder):
    folder = Path(folder)
    r = json.loads((folder / "sample.json").read_text(encoding="utf8"))
    times = np.asarray(r["timestamps_s"], float)
    if times.shape != (4,) or not np.isfinite(times).all() or not (np.diff(times) > 0).all():
        raise ValueError("Four strictly increasing synchronized timestamps required")
    Action(*r["action_mm_mm_deg"]).array()
    if r["split"] != split_for(r["shape"], r["episode_id"]):
        raise ValueError("Invalid split or OOD contamination")
    expected = {"wrist.png"} | {"%s_%d.png" % (side, i) for side in ("left", "right") for i in range(4)}
    if set(r["sha256"]) != expected:
        raise ValueError("Incomplete sensor frame manifest")
    for name, digest in r["sha256"].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Checksum failed: " + name)
        with Image.open(folder / name) as img:
            if img.mode != "RGB" or min(img.size) < 4:
                raise ValueError("Invalid RGB sensor frame")
    return r


def load_observation(folder):
    folder = Path(folder); r = validate_sample(folder)
    left = tuple(np.asarray(Image.open(folder / ("left_%d.png" % i)).convert("RGB")) for i in range(4))
    right = tuple(np.asarray(Image.open(folder / ("right_%d.png" % i)).convert("RGB")) for i in range(4))
    return Observation(Image.open(folder / "wrist.png").convert("RGB"), left, right,
                       tuple(r["timestamps_s"]), r["instruction"], r["shape"])


def export_dataset(raw, output, modality="vtla"):
    out = Path(output).resolve(); out.mkdir(parents=True, exist_ok=True)
    groups = {key: [] for key in ("train", "id_test", "ood_test")}
    index = {}
    for path in sorted(Path(raw).glob("*/sample.json")):
        record = validate_sample(path.parent); obs = load_observation(path.parent)
        media = out / "images" / record["id"]; media.mkdir(parents=True, exist_ok=True)
        images = []
        text = prompt(obs.instruction, obs.shape)
        if modality in ("vtla", "tla"):
            for side, frames in [("left", obs.left), ("right", obs.right)]:
                filename = media / (side + ".png"); mosaic(frames).save(filename); images.append(str(filename))
        else:
            text = text[text.index("Wrist camera:"):]
        if modality in ("vtla", "vla"):
            filename = media / "wrist.png"; obs.wrist.save(filename); images.append(str(filename))
        elif modality == "tla":
            text = text.replace("Wrist camera: <image>\n", "")
        else:
            raise ValueError("Unknown modality")
        item = {"messages": [{"role": "user", "content": text}, {"role": "assistant", "content":
                ActionCodec().encode(Action(*record["action_mm_mm_deg"]))}], "images": images}
        groups[record["split"]].append(item)
    if not sum(map(len, groups.values())):
        raise ValueError("No validated raw samples")
    for split, items in groups.items():
        filename = split + ".json"
        (out / filename).write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf8")
        index["vtla_" + split] = {"file_name": filename, "formatting": "sharegpt",
            "columns": {"messages": "messages", "images": "images"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant"}}
    (out / "dataset_info.json").write_text(json.dumps(index, indent=2), encoding="utf8")
    return {k: len(v) for k, v in groups.items()}

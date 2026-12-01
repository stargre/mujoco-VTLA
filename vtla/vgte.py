"""Per-finger 2x2 temporal mosaics, then wrist image, then action prediction.

Grid order (row-major chronological) and prompt wording are explicit assumptions.
The pretrained Qwen visual tower and merger implement encoder and adapter.
"""
import numpy as np
from PIL import Image


def mosaic(frames):
    if len(frames) != 4:
        raise ValueError("Exactly four tactile frames per finger required")
    images = [np.asarray(f) for f in frames]
    shape = images[0].shape
    if len(shape) != 3 or shape[2] != 3 or any(f.shape != shape or f.dtype != np.uint8 for f in images):
        raise ValueError("Aligned RGB uint8 tactile frames required")
    return Image.fromarray(np.concatenate([np.concatenate(images[:2], axis=1),
                                          np.concatenate(images[2:], axis=1)], axis=0))


def prompt(instruction, shape):
    return ("Left fingertip tactile history: <image>\nRight fingertip tactile history: <image>\n"
            "Wrist camera: <image>\n" + instruction + " Peg shape: " + shape +
            ". Output only [dx, dy, drz] decimal corrections in mm, mm, radians.")


def messages(instruction, shape, left, right, wrist, modality="vtla"):
    if modality not in ("vtla", "vla", "tla"):
        raise ValueError("Unknown modality")
    content = []
    if modality in ("vtla", "tla"):
        content.extend([{"type": "text", "text": "Left fingertip tactile history:"},
                        {"type": "image", "image": mosaic(left)},
                        {"type": "text", "text": "Right fingertip tactile history:"},
                        {"type": "image", "image": mosaic(right)}])
    if modality in ("vtla", "vla"):
        content.extend([{"type": "text", "text": "Wrist camera:"}, {"type": "image", "image": wrist}])
    content.append({"type": "text", "text": instruction + " Peg shape: " + shape +
                    ". Output only [dx, dy, drz] decimal corrections in mm, mm, radians."})
    return [{"role": "user", "content": content}]

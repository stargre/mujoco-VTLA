"""Local sensor-only HTTP bridge between Python3.8 sim and Python3.10 model."""
import base64
import io
import json
import urllib.request
from PIL import Image
import numpy as np
from .insertion_env import Observation


def encode_image(image):
    out = io.BytesIO()
    (image if isinstance(image, Image.Image) else Image.fromarray(image)).save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode("ascii")


def encode_observation(obs):
    return {"wrist": encode_image(obs.wrist), "left": [encode_image(f) for f in obs.left],
            "right": [encode_image(f) for f in obs.right], "timestamps": list(obs.timestamps),
            "instruction": obs.instruction, "shape": obs.shape}


def decode_observation(payload):
    if set(payload) != {"wrist", "left", "right", "timestamps", "instruction", "shape"}:
        raise ValueError("Only sensor observations, instruction and known shape are accepted")
    if len(payload["left"]) != 4 or len(payload["right"]) != 4:
        raise ValueError("Four frames per finger required")
    def image(text):
        return Image.open(io.BytesIO(base64.b64decode(text, validate=True))).convert("RGB")
    return Observation(image(payload["wrist"]), tuple(np.asarray(image(f)) for f in payload["left"]),
                       tuple(np.asarray(image(f)) for f in payload["right"]), tuple(payload["timestamps"]),
                       payload["instruction"], payload["shape"])


class RemotePolicy:
    def __init__(self, url):
        self.url = url

    def generate(self, observation):
        request = urllib.request.Request(self.url, data=json.dumps(encode_observation(observation)).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.load(response)["prediction"]

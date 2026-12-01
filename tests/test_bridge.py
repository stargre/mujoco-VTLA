import numpy as np
import pytest
from PIL import Image
from vtla.bridge import encode_observation, decode_observation
from vtla.insertion_env import Observation


def test_bridge_preserves_sensors_and_rejects_truth_fields():
    frames = tuple(np.full((8, 8, 3), i, np.uint8) for i in range(4))
    obs = Observation(Image.new("RGB", (8, 8)), frames, frames, (.05, .1, .15, .2), "insert", "square")
    wire = encode_observation(obs)
    decoded = decode_observation(wire)
    np.testing.assert_array_equal(decoded.left[-1], frames[-1])
    assert decoded.timestamps == obs.timestamps
    wire["error_mm_deg"] = [0, 0, 0]
    with pytest.raises(ValueError, match="Only sensor"):
        decode_observation(wire)

import json
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from vtla.actions import Action, ActionCodec, label, osc_commands
from vtla.geometry import assembly, polygon
from vtla.tactile import Contact, ContactRenderer
from vtla.vgte import mosaic, messages
from vtla.metrics import action_metrics, episode_metrics
from vtla.data import split_for, save_sample, validate_sample, export_dataset
from vtla.insertion_env import Observation


def test_label_deadband_negative_branch_and_limits():
    np.testing.assert_allclose(label([2, -2, 5], .6).array(), [-1, 1, -1.5])
    np.testing.assert_allclose(label([.2, -.2, 0], .6).array(), [0, 0, 0])
    np.testing.assert_allclose(label([.8, -.8, -1], 1).array(), [-.3, .3, 1])


@pytest.mark.parametrize("text", ["[true,0,0]", "[1,2]", "[NaN,0,0]", "[0,0,2]", "hello", "[2,0,0]", "[0,0,null]"])
def test_reject_invalid_model_actions(text):
    with pytest.raises((ValueError, TypeError)):
        ActionCodec().decode(text)


def test_codec_paper_example_and_osc_units():
    action = ActionCodec().decode("[-0.9,0.4,0.013]")
    assert action.drz_deg == pytest.approx(np.degrees(.013))
    np.testing.assert_allclose(ActionCodec().decode(ActionCodec().encode(action)).array(), action.array(), atol=1e-4)
    commands = osc_commands(Action(1, -1, 1.5), steps=10)
    total = np.sum(commands, axis=0)
    np.testing.assert_allclose(total[:2] * .05, [.001, -.001])
    assert total[5] * .5 == pytest.approx(np.radians(1.5))


def test_vgte_spatial_temporal_and_modality_order():
    frames = [np.full((8, 8, 3), i, dtype=np.uint8) for i in range(4)]
    image = np.array(mosaic(frames))
    assert [image[y, x, 0] for y, x in [(0, 0), (0, 8), (8, 0), (8, 8)]] == [0, 1, 2, 3]
    wrist = Image.new("RGB", (8, 8))
    content = messages("insert", "square", frames, frames, wrist)[0]["content"]
    assert [x["image"] for x in content if x["type"] == "image"][-1] is wrist
    with pytest.raises(ValueError):
        mosaic(frames[:3])


def test_contact_field_baseline_force_location():
    render = ContactRenderer()
    base, depth0 = render.render([])
    touch, depth1 = render.render([Contact(0, 0, 1)])
    _, depth2 = render.render([Contact(.004, 0, 2)])
    assert depth0.max() == 0 and not np.array_equal(base, touch)
    assert depth2.max() > depth1.max() > 0
    assert np.unravel_index(depth2.argmax(), depth2.shape)[1] > render.size//2


@pytest.mark.parametrize("shape", ["square", "triangle", "pentagon", "hexagon", "round"])
def test_real_hole_decomposition(shape):
    assets, peg, hole = assembly(shape, .6)
    assert len(hole.findall("geom")) == len(polygon(shape, .006))
    assert len(assets) == len(hole) + 1
    assert peg.find("freejoint") is not None


def test_metrics_and_zero_success():
    r = action_metrics([[.2, -.2, 1], [1, 0, 0]], [[.4, -.1, 1], [-1, 0, 0]], [.3, .3, .1])
    assert r["gcr_direction_pct"] == r["gcr_tolerance_pct"] == 50
    assert episode_metrics([{"success": False, "attempts": 15}])["mean_attempts_success_only"] is None


def test_raw_integrity_and_no_ood_training(tmp_path):
    assert split_for("round", "same") == "ood_test"
    frames = tuple(np.zeros((8, 8, 3), np.uint8) for _ in range(4))
    obs = Observation(Image.new("RGB", (8, 8)), frames, frames, (.05, .1, .15, .2), "insert", "round")
    raw = tmp_path / "raw"
    save_sample(raw, "sample", "episode", obs, Action(.1, -.1, 1), {})
    counts = export_dataset(raw, tmp_path / "processed")
    assert counts == {"train": 0, "id_test": 0, "ood_test": 1}
    (raw / "sample/left_0.png").write_bytes(b"corruption")
    with pytest.raises(ValueError, match="Checksum"):
        validate_sample(raw / "sample")

"""Optional real MuJoCo integration checks; explicit skips if unavailable."""
from xml.etree import ElementTree as ET
import pytest
from vtla.geometry import assembly


@pytest.mark.parametrize("shape", ["square", "triangle", "pentagon", "hexagon", "round"])
def test_assembly_compiles_and_steps(shape):
    mujoco = pytest.importorskip("mujoco")
    root = ET.Element("mujoco")
    assets, peg, hole = assembly(shape, .6)
    root.append(assets)
    world = ET.SubElement(root, "worldbody")
    peg.set("pos", "0 0 .08"); world.extend([peg, hole])
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    for _ in range(10):
        mujoco.mj_step(model, data)
    assert data.time > 0

"""Convex peg prisms and decomposed polygon hole walls in SI units.

Clearance means the total difference across opposing surfaces, not radial gap.
Circular holes use a 96-sided approximation; record this discretization.
"""
import math
from xml.etree import ElementTree as ET
import numpy as np

SIDES = {"triangle": 3, "square": 4, "pentagon": 5, "hexagon": 6, "round": 96}


def polygon(shape, apothem):
    n = SIDES[shape]
    radius = apothem / math.cos(math.pi / n)
    angles = np.arange(n) * 2 * math.pi / n + math.pi / n
    return np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1)


def prism_mesh(name, vertices, bottom, top):
    vertices = np.asarray(vertices)
    xyz = [(x, y, z) for z in (bottom, top) for x, y in vertices]
    return ET.Element("mesh", name=name, vertex=" ".join(str(float(v)) for p in xyz for v in p))


def assembly(shape="square", clearance_mm=0.6, peg_apothem=0.006, height=0.04):
    if shape not in SIDES or not 0.6 <= clearance_mm <= 2:
        raise ValueError("Unknown geometry or clearance outside paper range")
    assets = ET.Element("asset")
    peg_poly = polygon(shape, peg_apothem)
    assets.append(prism_mesh("peg_mesh", peg_poly, -height, 0))
    peg = ET.Element("body", name="vtla_peg")
    ET.SubElement(peg, "freejoint", name="vtla_peg_joint")
    ET.SubElement(peg, "geom", name="vtla_peg_geom", type="mesh", mesh="peg_mesh", mass="0.04",
                  friction="0.5 0.01 0.001", rgba="0.2 0.5 0.7 1")
    hole = ET.Element("body", name="vtla_hole")
    inner = polygon(shape, peg_apothem + clearance_mm / 2000)
    outer = polygon(shape, 0.035)
    for i in range(len(inner)):
        j = (i + 1) % len(inner)
        name = "hole_wall_" + str(i)
        assets.append(prism_mesh(name, [inner[i], outer[i], outer[j], inner[j]], -0.03, 0))
        ET.SubElement(hole, "geom", name=name, type="mesh", mesh=name, rgba="0.65 0.65 0.65 1",
                      friction="0.5 0.01 0.001")
    return assets, peg, hole

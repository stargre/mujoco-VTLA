"""Three insertion corrections, never generic seven-dimensional labels.

TLA equations (1)-(3), referenced by VTLA, have a duplicated >0 branch.
The negative branch below uses e<0, an explicitly documented correction.
"""
from dataclasses import dataclass
import json
import math
import numpy as np


@dataclass(frozen=True)
class Action:
    dx_mm: float
    dy_mm: float
    drz_deg: float

    def array(self):
        a = np.array([self.dx_mm, self.dy_mm, self.drz_deg], dtype=float)
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite action")
        return a


def label(error_mm_deg, clearance_mm):
    e = np.asarray(error_mm_deg, dtype=float)
    if e.shape != (3,) or not np.isfinite(e).all() or not 0.6 <= clearance_mm <= 2.0:
        raise ValueError("Expected finite [x_mm,y_mm,rz_deg] and clearance 0.6..2.0 mm")
    xy = -np.sign(e[:2]) * np.clip(np.abs(e[:2]) - clearance_mm / 2, 0, 1)
    return Action(*xy, float(np.clip(-e[2], -1.5, 1.5)))


class ActionCodec:
    """Decimal triplets matching the PDF p4 example [-0.9,0.4,0.013].

    mm/mm/radian interpretation of that example is provisional: VTLA does not
    explicitly resolve the angular serialization unit. Internal values are degrees.
    Do not inherit TLA's unspecified integer scaling into VTLA without evidence.
    """

    def encode(self, action):
        a = action.array()
        return json.dumps([round(float(a[0]), 6), round(float(a[1]), 6), round(math.radians(a[2]), 6)])

    def decode(self, text):
        a = json.loads(text)
        if not isinstance(a, list) or len(a) != 3 or any(type(v) not in (int, float) for v in a):
            raise ValueError("Expected JSON list of exactly three finite numbers")
        values = np.array([a[0], a[1], math.degrees(a[2])], dtype=float)
        if not np.isfinite(values).all() or (np.abs(values) > [1.000001, 1.000001, 1.5001]).any():
            raise ValueError("Correction exceeds label range")
        return Action(*values)


def osc_commands(action, translation_scale_m=0.05, rotation_scale_rad=0.5, steps=10):
    """World-frame OSC_POSE commands; scales must match controller config.

    Applies incremental yaw/translation in small steps, fixed closed gripper.
    No object truth or labels are read here.
    """
    if steps < 1 or translation_scale_m <= 0 or rotation_scale_rad <= 0:
        raise ValueError("Invalid controller scaling")
    a = action.array()
    command = np.array([a[0] / 1000 / translation_scale_m, a[1] / 1000 / translation_scale_m,
                        0, 0, 0, math.radians(a[2]) / rotation_scale_rad, 1])
    command[:6] /= steps
    if (np.abs(command) > 1).any():
        raise ValueError("OSC action would saturate")
    return [command.copy() for _ in range(steps)]

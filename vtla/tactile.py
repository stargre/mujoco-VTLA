"""Intermediate contact-driven deformation renderer, NOT TacFlex/GelStereo.

Actual MuJoCo contacts -> local normal force -> compliant height field ->
surface normals -> three directional Lambertian lights. No random images.
Effective linear foundation response is an uncalibrated modeling assumption.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Contact:
    u_m: float
    v_m: float
    force_n: float


class ContactRenderer:
    def __init__(self, size=128, width_m=0.018, young_pa=2e5, poisson=0.4, sigma_m=0.0015):
        if size < 4 or width_m <= 0 or young_pa <= 0 or not 0 <= poisson < 0.5 or sigma_m <= 0:
            raise ValueError("Invalid compliant surface parameters")
        self.size, self.width, self.sigma = size, width_m, sigma_m
        self.effective_modulus = young_pa / (1 - poisson ** 2)
        axis = np.linspace(-width_m / 2, width_m / 2, size)
        self.u, self.v = np.meshgrid(axis, axis)

    def render(self, contacts):
        depth = np.zeros_like(self.u)
        for c in contacts:
            if not np.isfinite([c.u_m, c.v_m, c.force_n]).all() or c.force_n < 0:
                raise ValueError("Invalid physical contact")
            amplitude = c.force_n / (self.effective_modulus * 2 * np.pi * self.sigma)
            depth += amplitude * np.exp(-((self.u - c.u_m)**2 + (self.v - c.v_m)**2) / (2 * self.sigma**2))
        depth = np.minimum(depth, 0.002)
        gy, gx = np.gradient(depth, self.width / (self.size - 1))
        normals = np.stack([-gx, -gy, np.ones_like(depth)], axis=-1)
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
        lights = np.array([[0.6, 0, 0.8], [-0.3, 0.52, 0.8], [-0.3, -0.52, 0.8]])
        image = (0.15 + 0.75 * np.maximum(0, normals @ lights.T)) * 255
        return np.clip(image, 0, 255).astype(np.uint8), depth


def mujoco_contacts(model, data, geom_name, axes=(0, 1)):
    """Extract only real contacts on named pad, transform world point to pad XY."""
    import mujoco
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    if gid < 0:
        raise ValueError("Unknown sensor geom: " + geom_name)
    rotation = data.geom_xmat[gid].reshape(3, 3)
    result = []
    for i in range(data.ncon):
        c = data.contact[i]
        if gid not in (c.geom1, c.geom2):
            continue
        force = np.zeros(6)
        mujoco.mj_contactForce(model, data, i, force)
        if force[0] <= 0:
            continue
        local = rotation.T @ (c.pos - data.geom_xpos[gid])
        result.append(Contact(float(local[axes[0]]), float(local[axes[1]]), float(force[0])))
    return result

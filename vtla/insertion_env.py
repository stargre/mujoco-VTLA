"""Experimental standalone robosuite Panda insertion task, not a LIBERO task.

Free peg, real fingerpad contacts, no weld or expert policy at inference.
Grasp initialization is an engineering adaptation and requires server validation.
"""
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import json
import math
import numpy as np
from PIL import Image
from .bootstrap import configure
from .geometry import assembly
from .tactile import ContactRenderer, mujoco_contacts
from .actions import osc_commands


@dataclass(frozen=True)
class Observation:
    wrist: object
    left: tuple
    right: tuple
    timestamps: tuple
    instruction: str
    shape: str


def make_domain(shape, clearance_mm):
    # Import only after bootstrap has configured EGL.
    from robosuite.environments.manipulation.single_arm_env import SingleArmEnv
    from robosuite.models.arenas import TableArena
    from robosuite.models.tasks import ManipulationTask

    class PandaInsertion(SingleArmEnv):
        def _load_model(self):
            super()._load_model()
            self.robots[0].robot_model.set_base_xpos(self.robots[0].robot_model.base_xpos_offset["table"](0.8))
            arena = TableArena(table_full_size=(0.8, 0.8, 0.05), table_offset=(0, 0, 0.8))
            arena.set_origin([0, 0, 0])
            self.model = ManipulationTask(arena, [robot.robot_model for robot in self.robots], [])
            assets, peg, hole = assembly(shape, clearance_mm)
            for asset in assets:
                self.model.asset.append(asset)
            peg.set("pos", "0 0 1.1")
            hole.set("pos", "0 0 0.9")
            self.model.worldbody.extend([peg, hole])

        def reward(self, action=None):
            return 0.0  # Evaluation owned by wrapper; no training rewards.

        def _check_success(self):
            return False

    return PandaInsertion


class InsertionEnv:
    def __init__(self, shape="square", clearance_mm=0.6, seed=0, require_gate=True):
        if require_gate:
            gate = Path("outputs/stage1/result.json")
            if not gate.exists() or json.loads(gate.read_text())["status"] != "passed":
                raise RuntimeError("Stage 1 LIBERO smoke gate must pass first")
        configure()
        from robosuite.controllers import load_controller_config
        controller = load_controller_config(default_controller="OSC_POSE")
        # Explicit physical scaling used by action adapter.
        controller.update(input_min=-1, input_max=1, output_max=[.05, .05, .05, .5, .5, .5],
                          output_min=[-.05, -.05, -.05, -.5, -.5, -.5], control_delta=True)
        self.shape, self.clearance = shape, clearance_mm
        self.rng = np.random.RandomState(seed)
        self.seed = seed
        self.env = make_domain(shape, clearance_mm)(robots="Panda", controller_configs=controller,
            has_renderer=False, has_offscreen_renderer=True, use_camera_obs=True,
            camera_names=["robot0_eye_in_hand"], camera_heights=224, camera_widths=224,
            control_freq=20, horizon=10000, ignore_done=True, hard_reset=False,
            initialization_noise=None)
        self.left, self.right, self.times = deque(maxlen=4), deque(maxlen=4), deque(maxlen=4)
        self.attempts = 0
        self.last_success = False
        self.reset()

    @property
    def raw(self):
        return self.env.sim.model._model, self.env.sim.data._data

    def reset(self):
        import mujoco
        self.env.reset()
        model, data = self.raw
        self.peg_id = self.env.sim.model.body_name2id("vtla_peg")
        self.hole_id = self.env.sim.model.body_name2id("vtla_hole")
        site = self.env.robots[0].eef_site_id
        eef = self.env.sim.data.site_xpos[site].copy()
        # Grasped initial state, no learned reaching/grasping task in this scope.
        self.env.sim.data.set_joint_qpos("vtla_peg_joint", np.r_[eef + [0, 0, .015], [1, 0, 0, 0]])
        self.start_error = self.rng.uniform([-2.5, -2.5, -5], [2.5, 2.5, 5])
        model.body_pos[self.hole_id] = eef + [-self.start_error[0]/1000, -self.start_error[1]/1000, -.075]
        yaw = -math.radians(self.start_error[2])
        model.body_quat[self.hole_id] = [math.cos(yaw/2), 0, 0, math.sin(yaw/2)]
        self.randomization = {"young_pa": float(self.rng.uniform(1e5, 5e5)),
                              "poisson": float(self.rng.uniform(.3, .48)),
                              "friction": float(self.rng.uniform(.2, .7))}
        self.renderer = ContactRenderer(young_pa=self.randomization["young_pa"], poisson=self.randomization["poisson"])
        self.env.sim.model.geom_friction[:] = [self.randomization["friction"], .01, .001]
        gripper = self.env.robots[0].gripper
        self.pad_names = [gripper.important_geoms[k][0] for k in ("left_fingerpad", "right_fingerpad")]
        for joint in gripper.joints:
            self.env.sim.data.set_joint_qpos(joint, .0065)
        mujoco.mj_forward(model, data)
        self.left.clear(); self.right.clear(); self.times.clear()
        self.attempts = 0; self.last_success = False
        for _ in range(4):
            self._step(np.array([0, 0, 0, 0, 0, 0, 1]))
        self.hover_z = float(self.env.sim.data.site_xpos[site][2])
        return self.observe()

    def _step(self, command):
        self.obs, _, _, _ = self.env.step(command)
        model, data = self.raw
        for name, history in zip(self.pad_names, (self.left, self.right)):
            contacts = mujoco_contacts(model, data, name, axes=(0, 2))
            history.append(self.renderer.render(contacts)[0])
        self.times.append(float(data.time))

    def observe(self):
        # Image flip matches robosuite camera convention; tactile images are local sensor coordinates.
        wrist = Image.fromarray(np.asarray(self.obs["robot0_eye_in_hand_image"])[::-1].astype("uint8"))
        return Observation(wrist, tuple(self.left), tuple(self.right), tuple(self.times),
                           "Predict the correct robot action to insert the peg.", self.shape)

    def truth(self):
        """Only collection/evaluation may read this method."""
        model, data = self.raw
        pos = data.xpos[self.peg_id] - data.xpos[self.hole_id]
        pm, hm = data.xmat[self.peg_id].reshape(3, 3), data.xmat[self.hole_id].reshape(3, 3)
        yaw = math.atan2(pm[1, 0], pm[0, 0]) - math.atan2(hm[1, 0], hm[0, 0])
        yaw = (yaw + math.pi) % (2 * math.pi) - math.pi
        return {"error_mm_deg": [pos[0]*1000, pos[1]*1000, math.degrees(yaw)],
                "depth_m": float(.04 - pos[2]), "time_s": float(data.time)}

    def collision(self):
        model, data = self.raw
        peg_geom = self.env.sim.model.geom_name2id("vtla_peg_geom")
        for c in data.contact[:data.ncon]:
            if peg_geom in (c.geom1, c.geom2):
                other = c.geom2 if c.geom1 == peg_geom else c.geom1
                if model.geom_bodyid[other] == self.hole_id:
                    return True
        return False

    def attempt(self):
        if self.attempts >= 15:
            raise RuntimeError("Maximum 15 insertion attempts reached")
        self.attempts += 1
        collided = False
        contact_wrist = None
        for _ in range(60):
            self._step(np.array([0, 0, -.02, 0, 0, 0, 1]))
            collided = self.collision()
            if collided:
                contact_wrist = self.observe().wrist
            if collided or self.truth()["depth_m"] >= .012:
                break
        for _ in range(4):
            self._step(np.array([0, 0, 0, 0, 0, 0, 1]))
        state = self.truth()
        # Must still be held near hand: a dropped peg is never insertion success.
        held_distance = np.linalg.norm(self.env.sim.data.body_xpos[self.peg_id] -
                                       self.env.sim.data.site_xpos[self.env.robots[0].eef_site_id])
        self.last_success = bool(state["depth_m"] >= .012 and not collided and held_distance < .03)
        observation = self.observe()
        if contact_wrist is not None:
            observation = Observation(contact_wrist, observation.left, observation.right, observation.timestamps,
                                      observation.instruction, observation.shape)
        return observation, {**state, "collision": collided, "success": self.last_success,
                                "attempts": self.attempts, "held_distance_m": float(held_distance)}

    def correct(self, action):
        # Retraction uses proprioception only; never repairs model predictions.
        site = self.env.robots[0].eef_site_id
        for _ in range(100):
            if self.env.sim.data.site_xpos[site][2] >= self.hover_z - .001:
                break
            self._step(np.array([0, 0, .04, 0, 0, 0, 1]))
        for command in osc_commands(action):
            self._step(command)

    def close(self):
        self.env.close()

"""Official-task smoke adapter, implemented independently from public APIs."""
import numpy as np
from .bootstrap import configure


class LiberoEnv:
    def __init__(self, suite="libero_spatial", task_id=0, init_state_id=0, seed=0):
        configure()
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
        from pathlib import Path
        suites = benchmark.get_benchmark_dict()
        if suite not in suites:
            raise ValueError("Unknown suite: " + suite)
        self.suite = suites[suite]()
        self.task = self.suite.get_task(task_id)
        states = self.suite.get_task_init_states(task_id)
        if not 0 <= init_state_id < len(states):
            raise IndexError("Invalid initial state")
        self.env = OffScreenRenderEnv(
            bddl_file_name=str(Path(get_libero_path("bddl_files")) / self.task.problem_folder / self.task.bddl_file),
            robots=["Panda"], controller="OSC_POSE", camera_names=["agentview", "robot0_eye_in_hand"],
            camera_heights=128, camera_widths=128, control_freq=20,
            render_gpu_device_id=0)
        self.env.seed(seed)
        self.env.reset()
        self.obs = self.env.set_init_state(states[init_state_id])

    def step(self, command):
        command = np.asarray(command, dtype=float)
        if command.shape != (7,) or not np.isfinite(command).all():
            raise ValueError("Invalid Panda OSC command")
        self.obs, reward, done, info = self.env.step(command)
        return self.obs, reward, done, info

    def close(self):
        self.env.close()

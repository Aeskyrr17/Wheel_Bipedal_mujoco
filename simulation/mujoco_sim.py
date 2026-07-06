from pathlib import Path

import mujoco
import mujoco.viewer


class MujocoSimulation:
    def __init__(self, model_path: Path):
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.viewer = None

    def __enter__(self):
        self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        return self

    def __exit__(self, *_):
        if self.viewer is not None:
            self.viewer.close()

    @property
    def running(self):
        return self.viewer.is_running()

    def step(self):
        mujoco.mj_step(self.model, self.data)
        self.viewer.sync()


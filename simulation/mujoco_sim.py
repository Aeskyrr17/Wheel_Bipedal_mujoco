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
        # mj_step 后 qpos/qvel 已经积分到新状态，但 sensordata 仍可能停留在
        # step 开始时的前向动力学结果。控制器下一周期读取的是 sensor，
        # 因此这里显式刷新一次，避免反馈固定滞后一拍。
        mujoco.mj_forward(self.model, self.data)
        self.viewer.sync()

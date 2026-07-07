"""MuJoCo 电机接口，也是仿真坐标与机器人坐标的唯一转换边界。"""

import math

import mujoco

from model.types import MotorFeedback


class MujocoMotorInterface:
    def __init__(self):
        self.actuator_ids = None

    def bind_model(self, model):
        """按 actuator 名称建立写入表，避免依赖 data.ctrl 的隐含数组顺序。"""
        names = [
            "right_phi1",
            "right_phi4",
            "left_phi1",
            "left_phi4",
            "right_torque",
            "left_torque",
        ]
        self.actuator_ids = {}
        for name in names:
            actuator_id = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                name,
            )
            if actuator_id < 0:
                raise ValueError("MuJoCo XML 中找不到 actuator：" + name)
            self.actuator_ids[name] = actuator_id

    def describe_actuators(self, model):
        """返回 actuator->joint 的启动检查信息。"""
        lines = []
        for actuator_id in range(model.nu):
            actuator_name = mujoco.mj_id2name(
                model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                actuator_id,
            )
            joint_id = int(model.actuator_trnid[actuator_id, 0])
            joint_name = mujoco.mj_id2name(
                model,
                mujoco.mjtObj.mjOBJ_JOINT,
                joint_id,
            )
            gear = model.actuator_gear[actuator_id].copy()
            lines.append(
                {
                    "actuator_index": actuator_id,
                    "actuator_name": actuator_name,
                    "joint_name": joint_name,
                    "gear": gear,
                }
            )
        return lines

    def read_feedback(self, data):
        position = {
            "right_phi1": float(data.sensor("right1_pos").data[0]) + math.pi / 2.0,
            "right_phi4": float(data.sensor("right2_pos").data[0]) + math.pi / 2.0,
            "left_phi1": -float(data.sensor("left1_pos").data[0]) + math.pi / 2.0,
            "left_phi4": -float(data.sensor("left2_pos").data[0]) + math.pi / 2.0,
            "right_wheel": float(data.sensor("rightwheel_pos").data[0]),
            "left_wheel": -float(data.sensor("leftwheel_pos").data[0]),
        }
        velocity = {
            "right_phi1": float(data.sensor("right1_vel").data[0]),
            "right_phi4": float(data.sensor("right2_vel").data[0]),
            "left_phi1": -float(data.sensor("left1_vel").data[0]),
            "left_phi4": -float(data.sensor("left2_vel").data[0]),
            "right_wheel": float(data.sensor("rightwheel_vel").data[0]),
            "left_wheel": -float(data.sensor("leftwheel_vel").data[0]),
        }
        return MotorFeedback(position, velocity)

    def write_torque(self, data, command):
        # 逻辑层输出机器人统一坐标下的力矩；本层是唯一 MuJoCo 符号转换边界。
        raw_command = {
            "right_phi1": command.right_phi1,
            "right_phi4": command.right_phi4,
            "left_phi1": -command.left_phi1,
            "left_phi4": -command.left_phi4,
            "right_torque": command.right_wheel,
            "left_torque": -command.left_wheel,
        }

        if self.actuator_ids is None:
            # 兼容旧调用路径；正式 main() 会先 bind_model()。
            data.ctrl[:] = [
                raw_command["right_phi1"],
                raw_command["right_phi4"],
                raw_command["left_phi1"],
                raw_command["left_phi4"],
                raw_command["right_torque"],
                raw_command["left_torque"],
            ]
            return

        for name, value in raw_command.items():
            data.ctrl[self.actuator_ids[name]] = value

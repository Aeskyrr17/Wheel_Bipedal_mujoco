"""MuJoCo 电机接口，也是仿真坐标与机器人坐标的唯一转换边界。"""

import math

from model.types import MotorFeedback


class MujocoMotorInterface:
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
        data.ctrl[:] = [
            command.right_phi1,
            command.right_phi4,
            -command.left_phi1,
            -command.left_phi4,
            command.right_wheel,
            -command.left_wheel,
        ]

"""MuJoCo IMU 接口。"""

import math

from model.types import ImuFeedback


class MujocoImuReader:
    def read_feedback(self, data):
        w, qx, qy, qz = data.sensor("orientation").data
        raw_roll = math.atan2(
            2.0 * (w * qx + qy * qz),
            1.0 - 2.0 * (qx * qx + qy * qy),
        )
        pitch_argument = max(-1.0, min(1.0, 2.0 * (w * qy - qz * qx)))
        raw_pitch = math.asin(pitch_argument)
        raw_yaw = math.atan2(
            2.0 * (w * qz + qx * qy),
            1.0 - 2.0 * (qy * qy + qz * qz),
        )
        gyro_x, gyro_y, gyro_z = data.sensor("angular_vel").data
        return ImuFeedback(
            -raw_roll,
            -raw_pitch,
            raw_yaw,
            -float(gyro_z),
            -float(gyro_y),
            float(gyro_x),
        )

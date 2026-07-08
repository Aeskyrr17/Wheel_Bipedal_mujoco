"""MuJoCo IMU 接口。"""

import math

from model.types import ImuFeedback


class MujocoImuReader:
    def __init__(self):
        self.total_yaw = 0.0
        self.last_yaw = None
        self.reset_total_yaw_pending = False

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
        yaw = float(raw_yaw)
        self._update_total_yaw(yaw)

        gyro_x, gyro_y, gyro_z = data.sensor("angular_vel").data
        accel_x, accel_y, accel_z = data.sensor("linear_accel").data
        return ImuFeedback(
            roll=-float(raw_roll),
            pitch=-float(raw_pitch),
            yaw=yaw,
            total_yaw=self.total_yaw,
            gyro_roll=-float(gyro_x),
            gyro_pitch=-float(gyro_y),
            gyro_yaw=float(gyro_z),
            quaternion=(
                float(w),
                float(qx),
                float(qy),
                float(qz),
            ),
            acceleration=(
                float(accel_x),
                float(accel_y),
                float(accel_z),
            ),
        )

    def _update_total_yaw(self, yaw):
        if self.reset_total_yaw_pending:
            self.total_yaw = 0.0
            self.reset_total_yaw_pending = False
        elif self.last_yaw is None:
            self.total_yaw = yaw
        else:
            yaw_delta = self._wrap_angle(yaw - self.last_yaw)
            self.total_yaw += yaw_delta
        self.last_yaw = yaw

    def reset_total_yaw(self):
        self.reset_total_yaw_pending = True

    @staticmethod
    def _wrap_angle(value):
        return (value + math.pi) % (2.0 * math.pi) - math.pi

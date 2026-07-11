"""里程计与速度融合。

这里参照工程里的 C++ Odometry：

1. VelFusionKF 的状态为 [x, v, a]；
2. 观测量为 [velocity, acceleration_x]；
3. acceleration_x 由 IMU 加速度旋转到世界系后，再投影到 yaw 对应的前进方向；
4. 输出 x、v、a_z。

本文件不再保留纯轮编码器旧接口。update() 的 yaw 统一使用 rad。
"""

import math

import numpy as np


class VelFusionKF:
    """三状态速度融合 KF，对应 C++ VelFusionKF。"""

    def __init__(self, dt=0.002, qq=5.0, rv=0.1, ra=50.0):
        self.dt = float(dt)
        self.qq = float(qq)
        self.rv = float(rv)
        self.ra = float(ra)

        dt2 = self.dt * self.dt
        dt3 = dt2 * self.dt
        dt4 = dt3 * self.dt

        self.F = np.array([
            [1.0, self.dt, 0.5 * dt2],
            [0.0, 1.0, self.dt],
            [0.0, 0.0, 1.0],
        ], dtype=float)

        self.Q = np.array([
            [dt3 / 20.0 * self.qq, dt4 / 8.0 * self.qq, dt3 / 6.0 * self.qq],
            [dt4 / 8.0 * self.qq, dt3 / 3.0 * self.qq, dt2 / 2.0 * self.qq],
            [dt3 / 6.0 * self.qq, dt2 / 2.0 * self.qq, self.dt * self.qq],
        ], dtype=float)

        self.H = np.array([
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=float)

        self.R = np.array([
            [self.rv, 0.0],
            [0.0, self.ra],
        ], dtype=float)

        self.P_init = np.array([
            [10.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [0.0, 0.0, 10.0],
        ], dtype=float)

        self.xhat = np.zeros(3)
        self.P = self.P_init.copy()

    def reset(self):
        self.xhat[:] = 0.0
        self.P = self.P_init.copy()

    def update_kalman(self, velocity, acceleration_x):
        measured = np.array([
            float(velocity),
            float(acceleration_x),
        ], dtype=float)

        # predict
        xhatminus = self.F @ self.xhat
        pminus = self.F @ self.P @ self.F.T + self.Q

        # correct
        residual = measured - self.H @ xhatminus
        residual_covariance = self.H @ pminus @ self.H.T + self.R
        kalman_gain = pminus @ self.H.T @ np.linalg.inv(residual_covariance)

        self.xhat = xhatminus + kalman_gain @ residual
        identity = np.eye(3)
        self.P = (identity - kalman_gain @ self.H) @ pminus

    def get_xhat(self):
        return float(self.xhat[0])

    def get_vhat(self):
        return float(self.xhat[1])

    def get_ahat(self):
        return float(self.xhat[2])


class Odometry:
    def __init__(self, wheel_radius, dt=0.002):
        self.wheel_radius = float(wheel_radius)
        self.dt = float(dt)

        self.x = 0.0
        self.dx = 0.0
        self.a_z = 0.0
        self.yaw = 0.0

        self.vel_kf = VelFusionKF(dt=self.dt)

    def reset(self):
        self.x = 0.0
        self.dx = 0.0
        self.a_z = 0.0
        self.yaw = 0.0
        self.vel_kf.reset()

    def update(
        self,
        quaternion,
        acceleration,
        velocity,
        yaw,
    ):
        """速度 + IMU 加速度融合，对应 C++ Odometry::Update。

        quaternion: [w, x, y, z]
        acceleration: [ax, ay, az] 或 [0, ax, ay, az]
        velocity: 速度观测，通常来自轮速/外部融合速度
        yaw: 航向角，单位 rad
        """
        q = self._normalize_quaternion(quaternion)
        acc_quat = self._acceleration_to_quaternion(acceleration)

        q_conj = np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)
        temp = self._quaternion_product(q, acc_quat)
        a_world = self._quaternion_product(temp, q_conj)

        yaw_rad = float(yaw)
        self.yaw = yaw_rad

        # C++ 写法：
        # sqrt(ax^2+ay^2) * cos(atan2(ay, ax) - yaw)
        # 等价于把世界水平加速度投影到 yaw 指向的前进方向。
        acceleration_x = (
            a_world[1] * math.cos(yaw_rad)
            + a_world[2] * math.sin(yaw_rad)
        )

        self.vel_kf.update_kalman(velocity, acceleration_x)

        self.x = self.vel_kf.get_xhat()
        self.dx = self.vel_kf.get_vhat()
        self.a_z = float(a_world[3])

        return self.x, self.dx

    def get_state(self):
        return {
            "x": self.x,
            "v": self.dx,
            "a_z": self.a_z,
            "yaw": self.yaw,
        }

    @staticmethod
    def _normalize_quaternion(quaternion):
        q = np.asarray(quaternion, dtype=float).reshape(-1)
        if q.shape[0] != 4:
            raise ValueError("quaternion 必须是 [w, x, y, z] 四元数")

        norm = float(np.linalg.norm(q))
        if norm <= 1e-12:
            raise ValueError("quaternion 范数过小")
        return q / norm

    @staticmethod
    def _acceleration_to_quaternion(acceleration):
        acc = np.asarray(acceleration, dtype=float).reshape(-1)
        if acc.shape[0] == 3:
            return np.array([0.0, acc[0], acc[1], acc[2]], dtype=float)
        if acc.shape[0] == 4:
            return acc.astype(float)
        raise ValueError("acceleration 必须是 [ax, ay, az] 或 [0, ax, ay, az]")

    @staticmethod
    def _quaternion_product(q1, q2):
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2

        return np.array([
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ], dtype=float)

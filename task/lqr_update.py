"""LQR 状态更新。

状态顺序严格对应离线动力学：
    [x, dx, theta_l, dtheta_l, theta_b, dtheta_b]
"""

import math
import numpy as np
from pathlib import Path

from task.odom import Odometry

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COEFFICIENT_FILE = PROJECT_ROOT / "config" / "lqr_poly_coefficients.npz"
LQRKcoefficients = np.load(COEFFICIENT_FILE)
MIN_FITTED_LENGTH = float(np.min(LQRKcoefficients["leg_lengths"]))
MAX_FITTED_LENGTH = float(np.max(LQRKcoefficients["leg_lengths"]))

class LQRController:
    def __init__(self, dt, wheel_radius):
        self.dt = dt
        self.odometry = Odometry(wheel_radius)

        self.x_ref = 0.0
        self.dx_ref = 0.0
        self.theta_l_ref = 0.0
        self.dtheta_l_ref = 0.0
        self.theta_b_ref = 0.0
        self.dtheta_b_ref = 0.0

        self.x = 0.0
        self.dx = 0.0
        self.theta_l = 0.0
        self.dtheta_l = 0.0
        self.theta_b = 0.0
        self.dtheta_b = 0.0

        self.last_theta_l = None

        self.Tout = np.zeros((2, 1)) #tau_w; tau_l


        self.K = np.zeros((2, 6))

    def states_update(
        self,
        fivebar_kinematics,
        pitch,
        gyro_pitch,
        wheel_position,
        wheel_speed,
    ):
        """更新并返回当前六维 LQR 状态。

        fivebar_kinematics 必须已经完成 resolve()，从而具有 phi 属性。
        VMC 的 phi 从局部 x+ 轴测量。
        """
        self.x, self.dx = self.odometry.update(
            wheel_position,
            wheel_speed,
        )

        self.theta_b = pitch
        self.dtheta_b = gyro_pitch
        self.theta_l = fivebar_kinematics.phi - math.pi / 2.0
#! 确认一下这里的正方向

        if self.last_theta_l is None:
            self.dtheta_l = 0.0
        else:
            angle_change = self.theta_l - self.last_theta_l
            angle_change = (angle_change + math.pi) % (2.0 * math.pi) - math.pi
            self.dtheta_l = angle_change / self.dt

        self.last_theta_l = self.theta_l

        state = np.array([
            self.x,
            self.dx,
            self.theta_l,
            self.dtheta_l,
            self.theta_b,
            self.dtheta_b,
        ])

        return state

    def state_error(self):
        """ """
        return np.array([
            self.x - self.x_ref,
            self.dx - self.dx_ref,
            self.theta_l - self.theta_l_ref,
            self.dtheta_l - self.dtheta_l_ref,
            self.theta_b - self.theta_b_ref,
            self.dtheta_b - self.dtheta_b_ref,
        ])

    def update_K(self, L_0):
        """根据当前虚拟腿长 L_0 更新 LQR-K 矩阵"""
        L_0 = float(np.clip(L_0, MIN_FITTED_LENGTH, MAX_FITTED_LENGTH))
        for input_index in range(2):
            for state_index in range(6):
                self.K[input_index, state_index] = np.polyval(
                    LQRKcoefficients["coefficients"][input_index, state_index],
                    L_0,
                )

    def update_lqr(self, K):
        state_error = self.state_error().reshape((6, 1))
        self.Tout = -K @ state_error
        return self.Tout.flatten()

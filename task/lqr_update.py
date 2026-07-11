"""LQR 状态更新。

状态顺序严格对应离线动力学：
    [x, dx, theta_l, dtheta_l, theta_b, dtheta_b]

输入顺序严格对应整车共模等效模型：
    [tau_w_total, tau_l_total]

也就是左右轮总力矩、左右虚拟髋总力矩。控制器会在对称共模下
再把 total 平均分给左右两侧。
"""

import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COEFFICIENT_FILE = PROJECT_ROOT / "config" / "lqr_poly_coefficients.npz"
LQRKcoefficients = np.load(COEFFICIENT_FILE)
MIN_FITTED_LENGTH = float(np.min(LQRKcoefficients["leg_lengths"]))
MAX_FITTED_LENGTH = float(np.max(LQRKcoefficients["leg_lengths"]))

class LQRController:
    def __init__(self, dt, wheel_radius):
        self.dt = dt
        self.wheel_radius = wheel_radius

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

        self.Tout = np.zeros((2, 1)) # tau_w_total; tau_l_total


        self.K = np.zeros((2, 6))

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

    def calculate(self, observed_state, reference_state, leg_length):
        """使用外部整车状态计算 [tau_w_total, tau_l_total]。"""
        observed_state = np.asarray(observed_state, dtype=float)
        reference_state = np.asarray(reference_state, dtype=float)
        if observed_state.shape != (6,) or reference_state.shape != (6,):
            raise ValueError("LQR 状态和参考状态必须是长度为 6 的数组")

        self.x, self.dx, self.theta_l, self.dtheta_l, self.theta_b, self.dtheta_b = observed_state
        self.x_ref, self.dx_ref, self.theta_l_ref, self.dtheta_l_ref, self.theta_b_ref, self.dtheta_b_ref = reference_state
        self.update_K(leg_length)
        return self.update_lqr(self.K)
    
    def reset(self):
        self.x = 0.0
        self.dx = 0.0
        self.theta_l = 0.0
        self.dtheta_l = 0.0
        self.theta_b = 0.0
        self.dtheta_b = 0.0

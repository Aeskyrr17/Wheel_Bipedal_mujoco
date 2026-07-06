import math
from dataclasses import dataclass

import numpy as np

from config.robot_config import LegGeometry
from model.types import LegState


@dataclass
class FiveBarResult:
    state: LegState
    phi_1: float
    phi_2: float
    phi_3: float
    phi_4: float
    phi_0: float


class FiveBarKinematics:
    def __init__(self, geometry: LegGeometry, dt: float, side: str):
        if side not in {"left", "right"}:
            raise ValueError("side must be 'left' or 'right'")
        self.g = geometry
        self.dt = dt
        self.side = side
        self._last_length = None
        self._last_phi_0 = None
        self.result = None

    def update(self, motor_1: float, motor_2: float, pitch: float, gyro_pitch: float) -> LegState:
        sign = -1.0 if self.side == "left" else 1.0
        phi_1 = sign * motor_1 + math.pi / 2.0
        phi_4 = sign * motor_2 + math.pi / 2.0
        x_b = self.g.upper_1 * math.cos(phi_1)
        y_b = self.g.upper_1 * math.sin(phi_1)
        x_d = self.g.hip_spacing + self.g.upper_2 * math.cos(phi_4)
        y_d = self.g.upper_2 * math.sin(phi_4)
        a = 2.0 * self.g.lower_1 * (x_d - x_b)
        b = 2.0 * self.g.lower_1 * (y_d - y_b)
        bd = math.hypot(x_d - x_b, y_d - y_b)
        c = self.g.lower_1**2 + bd**2 - self.g.lower_2**2
        root = math.sqrt(max(0.0, a * a + b * b - c * c))
        phi_2 = 2.0 * math.atan2(b + root, a + c)
        phi_3 = math.atan2(y_b - y_d + self.g.lower_1 * math.sin(phi_2),
                           x_b - x_d + self.g.lower_1 * math.cos(phi_2))
        x_c = x_b + self.g.lower_1 * math.cos(phi_2)
        y_c = y_b + self.g.lower_1 * math.sin(phi_2)
        length = math.hypot(x_c - self.g.hip_spacing / 2.0, y_c)
        phi_0 = math.atan2(y_c, x_c - self.g.hip_spacing / 2.0)
        length_rate = 0.0 if self._last_length is None else (length - self._last_length) / self.dt
        phi_rate = 0.0 if self._last_phi_0 is None else self._angle_delta(phi_0, self._last_phi_0) / self.dt
        self._last_length, self._last_phi_0 = length, phi_0
        theta = math.pi / 2.0 - phi_0 - pitch
        state = LegState(length, length_rate, theta, -phi_rate - gyro_pitch)
        self.result = FiveBarResult(state, phi_1, phi_2, phi_3, phi_4, phi_0)
        return state

    def virtual_to_joint_torque(self, axial_force: float, hip_torque: float, limit: float) -> tuple[float, float]:
        r = self.result
        if r is None:
            raise RuntimeError("update() must be called before torque mapping")
        denominator = math.sin(r.phi_3 - r.phi_2)
        if abs(denominator) < 1e-6:
            denominator = math.copysign(1e-6, denominator or 1.0)
        length = max(r.state.length, 1e-6)
        j11 = self.g.upper_1 * math.sin(r.phi_0-r.phi_3) * math.sin(r.phi_1-r.phi_2) / denominator
        j12 = self.g.upper_1 * math.cos(r.phi_0-r.phi_3) * math.sin(r.phi_1-r.phi_2) / (length*denominator)
        j21 = self.g.upper_2 * math.sin(r.phi_0-r.phi_2) * math.sin(r.phi_3-r.phi_4) / denominator
        j22 = self.g.upper_2 * math.cos(r.phi_0-r.phi_2) * math.sin(r.phi_3-r.phi_4) / (length*denominator)
        return (float(np.clip(j11*axial_force + j12*hip_torque, -limit, limit)),
                float(np.clip(j21*axial_force + j22*hip_torque, -limit, limit)))

    @staticmethod
    def _angle_delta(current: float, previous: float) -> float:
        return (current - previous + math.pi) % (2.0 * math.pi) - math.pi


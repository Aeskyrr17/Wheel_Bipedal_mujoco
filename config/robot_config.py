from dataclasses import dataclass, field


@dataclass(frozen=True)
class LegGeometry:
    upper_1: float = 0.075
    lower_1: float = 0.14
    lower_2: float = 0.14
    upper_2: float = 0.075
    hip_spacing: float = 0.08


@dataclass(frozen=True)
class RobotConfig:
    dt: float = 0.002
    wheel_radius: float = 0.06
    min_leg_length: float = 0.10
    max_leg_length: float = 0.17
    stand_leg_length: float = 0.209
    wheel_torque_limit: float = 5.0
    hip_torque_limit: float = 1.8
    body_mass: float = 2.491
    wheel_mass: float = 0.6
    total_leg_mass: float = 0.17084
    gravity: float = 9.81
    leg: LegGeometry = field(default_factory=LegGeometry)

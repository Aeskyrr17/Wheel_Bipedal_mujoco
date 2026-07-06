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
    max_leg_length: float = 0.14
    wheel_torque_limit: float = 1.5
    hip_torque_limit: float = 1.8
    leg: LegGeometry = field(default_factory=LegGeometry)


from dataclasses import dataclass


@dataclass
class Command:
    velocity: float = 0.0
    yaw_rate: float = 0.0
    leg_length: float = 0.10
    ground_detection_enabled: bool = False
    paused: bool = False


@dataclass
class RobotState:
    # 关节位置和速度保持 MuJoCo 原始正方向；左右镜像由逻辑层处理。
    joint_position: dict[str, float]
    joint_velocity: dict[str, float]
    roll: float
    pitch: float
    yaw: float
    gyro_roll: float
    gyro_pitch: float
    gyro_yaw: float


@dataclass
class MotorFeedback:
    position: dict[str, float]
    velocity: dict[str, float]


@dataclass
class ImuFeedback:
    roll: float
    pitch: float
    yaw: float
    gyro_roll: float
    gyro_pitch: float
    gyro_yaw: float


@dataclass
class MotorTorqueCommand:
    right_phi1: float = 0.0
    right_phi4: float = 0.0
    left_phi1: float = 0.0
    left_phi4: float = 0.0
    right_wheel: float = 0.0
    left_wheel: float = 0.0


@dataclass
class LegState:
    length: float
    length_rate: float
    theta: float
    theta_rate: float


@dataclass
class ActuatorCommand:
    # 写入 hardware/actuators.py 前，应由逻辑层转换为 MuJoCo 原始方向。
    right_hip_1: float = 0.0
    right_hip_2: float = 0.0
    left_hip_1: float = 0.0
    left_hip_2: float = 0.0
    right_wheel: float = 0.0
    left_wheel: float = 0.0

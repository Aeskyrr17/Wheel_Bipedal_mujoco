from dataclasses import dataclass


@dataclass
class Command:
    # 输入层 raw_cmd：cmd_update 会把它整理成 ChassisCmd。
    velocity: float = 0.0
    # 普通转向：yaw 速度目标 rad/s。spin 模式另走 spin 标志。
    dyaw: float = 0.0
    # 腿长位置目标 m。
    leg_length: float = 0.12
    ground_detection_enabled: bool = False
    paused: bool = False
    spin: bool = False
    jump: bool = False
    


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
    # yaw 是单圈角，范围通常为 [-pi, pi]；total_yaw 是连续展开角，可超过 pi。
    yaw: float
    total_yaw: float
    gyro_roll: float
    gyro_pitch: float
    gyro_yaw: float
    # quaternion 为 [w, x, y, z]，acceleration 为 [ax, ay, az]。
    # 二者保持同一 IMU/MuJoCo sensor 坐标来源，供 odometry 做融合。
    quaternion: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    acceleration: tuple[float, float, float] = (0.0, 0.0, 0.0)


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

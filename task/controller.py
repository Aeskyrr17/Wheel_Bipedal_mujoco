"""整车控制器。

主线只看三个函数：

    update()
        -> update_feedback()
        -> run_control()
        -> map_to_motors()

约定：
* 输入 motor_feedback / imu_feedback 已经是机器人统一坐标；
* LQR 输出整车共模总力矩；
* 左右腿差异只在 run_control() 里作为 Roll/Yaw/腿同步差模叠加；
* MuJoCo 正负号转换不在本文件处理。
"""

import math
import numpy as np

from model.types import MotorTorqueCommand
from task.odom import Odometry
from task.vmc import FiveBarVMC
from task.lqr_update import LQRController
from utils.pid import PID


class ControllerState:
    DISABLED = "disabled"
    STAND = "stand"
    NORMAL = "normal"
    SPIN = "spin"
    JUMP = "jump"
    FAULT = "fault"


class RobotController:
    def __init__(self, config):
        self.config = config
        self.state = ControllerState.DISABLED
        self.previous_state = ControllerState.DISABLED
        self.fault_reason = ""

        self.left_vmc = FiveBarVMC(config)
        self.right_vmc = FiveBarVMC(config)
        self.odometry = Odometry(config.wheel_radius, config.dt)
        self.lqr = LQRController(config.dt, config.wheel_radius)

        # 目前的最小控制器参数。这里不做调参，只保持原来的数值。
        self.left_length_pid = PID(1000, 0.0, 8.0, config.dt, 80.0)
        self.right_length_pid = PID(1000, 0.0, 8.0, config.dt, 80.0)
        self.roll_pid = PID(0.2, 0.0, 0.01, config.dt, 0.2)
        self.yaw_pid = PID(0.5, 0.0, 0.01, config.dt, 3)
        self.yaw_spd_pid = PID(0.5, 0.0, 0.01, config.dt, 10)        # 单位是左右轮差动力矩 N*m。
        self.phi_sync_pid = PID(10, 0.0, 0.01, config.dt, 1000.0)

        # LQR 观测状态：[x, dx, theta_l, dtheta_l, theta_b, dtheta_b]
        self.observed_state = np.zeros(6)
        self.average_leg_length = 0.0

        # 腿部速度估计，用差分
        self.left_leg_length_rate = 0.0
        self.right_leg_length_rate = 0.0
        self.left_phi_rate = 0.0
        self.right_phi_rate = 0.0
        self.last_left_length = None
        self.last_right_length = None
        self.last_left_phi = None
        self.last_right_phi = None

        # 给target
        self.target_velocity = 0.0
        self.target_leg_length = config.stand_leg_length
        self.target_yaw = 0.0
        self.target_yaw_spd = 0.0
        self.spin_yaw_spd = 4*math.pi  # rad/s
        self.position_reference = 0.0
        self.position_hold_enabled = False
        self.spin_active_last = False

        # 给 telemetry 用，记录最近一次 LQR 输出。
        self.last_common_wheel_torque = 0.0
        self.last_common_hip_torque = 0.0

    def update(self, command, motor_feedback, imu_feedback):
        """每个控制周期调用一次，返回机器人统一坐标下的六路电机力矩。"""
        if self._has_invalid_feedback(motor_feedback, imu_feedback):
            self._set_fault("传感器数据包含 NaN 或无穷大")
            return self._zero_command()

        try:
            self.update_feedback(motor_feedback, imu_feedback)
        except (ValueError, ZeroDivisionError) as error:
            self._set_fault(str(error))
            return self._zero_command()

        if self.state == ControllerState.DISABLED:
            self.position_reference = self.observed_state[0]
            self.position_hold_enabled = False
            return self._zero_command()

        if self.state == ControllerState.FAULT:
            return self._zero_command()

        if (
            self.state == ControllerState.STAND
            or self.state == ControllerState.NORMAL
            or self.state == ControllerState.SPIN
        ):
            virtual_command = self.run_normal_control(command, imu_feedback)
            return self.map_to_motors(virtual_command)

        self._set_fault("未知控制器状态：" + str(self.state))
        return self._zero_command()

    def update_feedback(self, motor_feedback, imu_feedback):
        position = motor_feedback.position
        velocity = motor_feedback.velocity

        # 五连杆正运动学
        self.left_vmc.resolve(position["left_phi1"], position["left_phi4"])
        self.right_vmc.resolve(position["right_phi1"], position["right_phi4"])

        # 里程计。速度观测来自左右轮速平均，yaw 单位为 rad。
        average_wheel_velocity = 0.5 * (velocity["left_wheel"] + velocity["right_wheel"]) * self.config.wheel_radius
        average_x, average_dx = self.odometry.update(
            imu_feedback.quaternion,
            imu_feedback.acceleration,
            average_wheel_velocity,
            imu_feedback.yaw,
        )

        # 腿长和腿角速度。当前先沿用数值差分。
        self.left_leg_length_rate = self._differentiate(
            self.left_vmc.length,
            self.last_left_length,
            angle=False,
        )
        self.right_leg_length_rate = self._differentiate(
            self.right_vmc.length,
            self.last_right_length,
            angle=False,
        )
        self.left_phi_rate = self._differentiate(
            self.left_vmc.phi,
            self.last_left_phi,
            angle=True,
        )
        self.right_phi_rate = self._differentiate(
            self.right_vmc.phi,
            self.last_right_phi,
            angle=True,
        )

        self.last_left_length = self.left_vmc.length
        self.last_right_length = self.right_vmc.length
        self.last_left_phi = self.left_vmc.phi
        self.last_right_phi = self.right_vmc.phi

        # LQR
        average_local_leg_angle = 0.5 * (
            self.left_vmc.phi + self.right_vmc.phi - math.pi
        )
        average_local_leg_rate = 0.5 * (
            self.left_phi_rate + self.right_phi_rate
        )

        theta_l = average_local_leg_angle + imu_feedback.pitch
        dtheta_l = average_local_leg_rate + imu_feedback.gyro_pitch

        self.average_leg_length = 0.5 * (self.left_vmc.length + self.right_vmc.length)
        self.observed_state[:] = [
            average_x,
            average_dx,
            theta_l,
            dtheta_l,
            imu_feedback.pitch,
            imu_feedback.gyro_pitch,
        ]

    def run_normal_control(self, command, imu_feedback):
        """控制律：LQR 共模 + 腿长/Roll/Yaw/腿角同步差模。"""
        # 1. 更新参考量。
        self.target_leg_length = command.leg_length
        self.target_yaw = command.yaw_position
        self.target_velocity = command.velocity

        spin_active = command.spin or self.state == ControllerState.SPIN
        self._handle_spin_transition(spin_active)

        if spin_active:
            self.target_velocity = 0.0
            self.target_yaw_spd = self.spin_yaw_spd
        else:
            self.target_yaw_spd = 0.0

        # 前后输入是速度命令， LQR 使用的是位置参考 + 速度参考。
        # 静止时锁住当前位置；运动时生成下一步位置参考 x_ref = x + v_ref * dt。
        if abs(self.target_velocity) < 0.002:
            if not self.position_hold_enabled:
                self.position_reference = self.observed_state[0]
            self.position_hold_enabled = True
        else:
            self.position_reference += self.target_velocity * self.config.dt
            self.position_hold_enabled = False

        # 腿长控制，Roll
        roll_correction = self.roll_pid.update(
            measurement=imu_feedback.roll,
            target=0.0,
        )
        left_target = float(np.clip(
            self.target_leg_length - roll_correction,
            self.config.min_leg_length,
            self.config.stand_leg_length + 0.025,
        ))
        right_target = float(np.clip(
            self.target_leg_length + roll_correction,
            self.config.min_leg_length,
            self.config.stand_leg_length + 0.025,
        ))

        total_mass = (
            self.config.body_mass
            + 2.0 * self.config.wheel_mass
            + self.config.total_leg_mass
        )
        support_force = total_mass * self.config.gravity / 2.0
        left_force = support_force + self.left_length_pid.update(
            measurement=self.left_vmc.length,
            target=left_target,
        )
        right_force = support_force + self.right_length_pid.update(
            measurement=self.right_vmc.length,
            target=right_target,
        )

        # LQR_ref
        reference_state = np.array([
            self.position_reference,
            self.target_velocity,
            0.0,
            0.0,
            0.0,
            0.0,
        ])
        #总轮速
        common_wheel_torque, common_hip_torque = self.lqr.calculate(
            self.observed_state,
            reference_state,
            self.average_leg_length,
        )
        common_wheel_torque = float(common_wheel_torque)
        common_hip_torque = float(common_hip_torque)
        self.last_common_wheel_torque = common_wheel_torque
        self.last_common_hip_torque = common_hip_torque

        # 左右腿角同步
        leg_angle_error = self.left_vmc.phi - self.right_vmc.phi
        leg_sync_torque = self.phi_sync_pid.update(
            measurement=leg_angle_error,
            target=0.0,
        )
        if spin_active:
            # spin 模式：恒定 yaw 角速度控制，单位 rad/s。
            yaw_torque = self.yaw_spd_pid.update(
                measurement=imu_feedback.gyro_yaw,
                target=self.target_yaw_spd,
            )
        else:
            # 普通模式：yaw 位置角控制。target_yaw 和 total_yaw 都是连续，单位 rad。
            # PID 内部误差为 target - measurement，即 target_yaw - total_yaw。
            yaw_torque = self.yaw_pid.update(
                measurement=imu_feedback.total_yaw,
                target=self.target_yaw,
            )

        # 整体输出，Roll/Yaw/腿同步作为差模叠加。
        return {
            "left_force": left_force,
            "right_force": right_force,
            "left_virtual_hip_torque": 0.5 * common_hip_torque + leg_sync_torque,
            "right_virtual_hip_torque": 0.5 * common_hip_torque - leg_sync_torque,
            "left_wheel_torque": 0.5 * common_wheel_torque + yaw_torque,
            "right_wheel_torque": 0.5 * common_wheel_torque - yaw_torque,
        }

    def map_to_motors(self, virtual_command):
        #映射为六路电机力矩
        left_hip_1, left_hip_4 = self.left_vmc.virtual_to_motor_torque(
            virtual_command["left_force"],
            virtual_command["left_virtual_hip_torque"],
        )
        right_hip_1, right_hip_4 = self.right_vmc.virtual_to_motor_torque(
            virtual_command["right_force"],
            virtual_command["right_virtual_hip_torque"],
        )

        hip_limit = self.config.hip_torque_limit
        wheel_limit = self.config.wheel_torque_limit

    #发送指令给电机
        return MotorTorqueCommand(
            right_phi1=float(np.clip(right_hip_1, -hip_limit, hip_limit)),
            right_phi4=float(np.clip(right_hip_4, -hip_limit, hip_limit)),
            left_phi1=float(np.clip(left_hip_1, -hip_limit, hip_limit)),
            left_phi4=float(np.clip(left_hip_4, -hip_limit, hip_limit)),
            right_wheel=float(np.clip(
                virtual_command["right_wheel_torque"],
                -wheel_limit,
                wheel_limit,
            )),
            left_wheel=float(np.clip(
                virtual_command["left_wheel_torque"],
                -wheel_limit,
                wheel_limit,
            )),
        )

    # ==================== 状态机和通用工具 ====================

    def request_state(self, new_state):
        """外部请求状态切换。FAULT 只能通过 reset_fault() 离开。"""
        valid_states = (
            ControllerState.DISABLED,
            ControllerState.STAND,
            ControllerState.NORMAL,
            ControllerState.SPIN,
            ControllerState.JUMP,
            ControllerState.FAULT,
        )
        if new_state not in valid_states:
            raise ValueError("未知控制器状态：" + str(new_state))
        if self.state == ControllerState.FAULT and new_state != ControllerState.FAULT:
            return False
        self._change_state(new_state)
        return True

    def reset_fault(self):
        """清除故障并回到失能状态。"""
        self.fault_reason = ""
        self._change_state(ControllerState.DISABLED)

    def _change_state(self, new_state):
        if new_state == self.state:
            return
        self.previous_state = self.state
        self.state = new_state

        if new_state == ControllerState.DISABLED:
            self.position_hold_enabled = False
        if new_state == ControllerState.FAULT:
            self.position_hold_enabled = False

    def _set_fault(self, reason):
        self.fault_reason = str(reason)
        self._change_state(ControllerState.FAULT)

    def _handle_spin_transition(self, spin_active):
        if spin_active and not self.spin_active_last:
            self.yaw_spd_pid.reset()

        if self.spin_active_last and not spin_active:
            # self.odometry.reset()
            self.observed_state[0] = 0.0
            self.observed_state[1] = 0.0
            # self.position_reference = 0.0
            self.position_hold_enabled = False
            # self.yaw_spd_pid.reset()
            self.yaw_pid.reset()

        self.spin_active_last = spin_active

    def _differentiate(self, value, previous_value, angle):
        if previous_value is None:
            return 0.0
        change = value - previous_value
        if angle:
            change = (change + math.pi) % (2.0 * math.pi) - math.pi
        return change / self.config.dt

    @staticmethod
    def _wrap_angle(value):
        return (value + math.pi) % (2.0 * math.pi) - math.pi

    @staticmethod
    def _has_invalid_feedback(motor_feedback, imu_feedback):
        values = list(motor_feedback.position.values())
        values += list(motor_feedback.velocity.values())
        values += [
            imu_feedback.roll,
            imu_feedback.pitch,
            imu_feedback.yaw,
            imu_feedback.total_yaw,
            imu_feedback.gyro_roll,
            imu_feedback.gyro_pitch,
            imu_feedback.gyro_yaw,
        ]
        values += list(imu_feedback.quaternion)
        values += list(imu_feedback.acceleration)
        return not all(math.isfinite(float(value)) for value in values)

    @staticmethod
    def _zero_command():
        return MotorTorqueCommand()

"""整车控制器。
    update()
        -> update_feedback()
        -> run_control()
        -> map_to_motors()
"""

import math
import numpy as np

from model.types import MotorTorqueCommand
from task.odom import Odometry
from task.vmc import FiveBarVMC
from task.lqr_update import LQRController
from utils.pid import PID
from utils.slope import Slope


class ControllerState:
    DISABLED = "disabled"
    STAND = "stand"
    NORMAL = "normal"
    SPIN = "spin"
    JUMP = "jump"
    FAULT = "fault"


class JumpState:
    PREPARE = "prepare"
    EXTENDING = "extending"
    IN_AIR = "in_air"
    LANDING = "landing"


class PendulumLeg:
    def __init__(self, config, side):
        self.config = config
        self.side = side
        self.vmc = FiveBarVMC(config)
    #腿长pid
        self.length_pid = PID(1000, 0.0, 8.0, config.dt, 80.0)

        self.length_rate = 0.0
        self.phi_rate = 0.0
        self.last_length = None
        self.last_phi = None
        total_mass = (
            config.body_mass
            + 2.0 * config.wheel_mass
            + config.total_leg_mass
        )
        self.support_force = total_mass * config.gravity / 2.0

        # Keep every target inside the original feat:spin configuration range.
        self.jump_prepare_len = config.min_leg_length
        self.jump_extend_len = config.max_leg_length
        self.jump_inair_len = config.min_leg_length
        self.jump_air_to_landing_len = min(
            config.min_leg_length + 0.02,
            config.max_leg_length,
        )
        self.jump_landing_len = float(np.clip(
            config.stand_leg_length,
            config.min_leg_length,
            config.max_leg_length,
        ))
        self.jump_len_pid = PID(4000, 0.0, 100.0, config.dt, 1000.0)

    #将电机反馈通过VMC转换为腿长和摆角，计算d腿长和d摆角
    def solve(self, motor_feedback):
        position = motor_feedback.position
        self.vmc.resolve(
            position[f"{self.side}_phi1"],
            position[f"{self.side}_phi4"],
        )

        if self.last_length is None:
            self.length_rate = 0.0
        else:
            self.length_rate = (
                self.vmc.length - self.last_length
            ) / self.config.dt

        if self.last_phi is None:
            self.phi_rate = 0.0
        else:
            phi_change = self.vmc.phi - self.last_phi
            phi_change = (phi_change + math.pi) % (2.0 * math.pi) - math.pi
            self.phi_rate = phi_change / self.config.dt

        self.last_length = self.vmc.length
        self.last_phi = self.vmc.phi

    #腿长控制
    def length_control(self, target_length):
        return self.support_force + self.length_pid.update(
            measurement=self.vmc.length,
            target=target_length,
        )

    def jump_len_control(self, target_length):
        return self.support_force + self.jump_len_pid.update(
            measurement=self.vmc.length,
            target=target_length,
        )

    #将虚拟力矩映射为电机力矩
    def torque_control(self, force, virtual_hip_torque, wheel_torque):
        hip_1, hip_4 = self.vmc.virtual_to_motor_torque(
            force,
            virtual_hip_torque,
        )
        return hip_1, hip_4, wheel_torque


class RobotController:
    def __init__(self, config):
        self.config = config
        self.state = ControllerState.DISABLED
        self.previous_state = ControllerState.DISABLED
        self.fault_reason = ""
        self.jump_state = JumpState.PREPARE

        self.left_leg = PendulumLeg(config, "left")
        self.right_leg = PendulumLeg(config, "right")
        self.left_vmc = self.left_leg.vmc
        self.right_vmc = self.right_leg.vmc
        self.odometry = Odometry(config.wheel_radius, config.dt)
        self.lqr = LQRController(config.dt, config.wheel_radius)

        self.roll_pid = PID(0.2, 0.0, 0.01, config.dt, 0.2)
        self.yaw_pid = PID(0.5, 0.0, 0.01, config.dt, 3)
        self.yaw_spd_pid = PID(0.5, 0.0, 0.01, config.dt, 10)        # 单位是左右轮差动力矩 N*m。
        self.phi_sync_pid = PID(10, 0.0, 0.01, config.dt, 1000.0)

        # LQR状态[x, dx, theta_l, dtheta_l, theta_b, dtheta_b]
        self.observedX = np.zeros(6)
        self.refX = np.zeros(6)
        # 兼容已有诊断/可视化代码里的旧名字。
        self.observed_state = self.observedX
        self.average_leg_length = 0.0

        self.leg_length_ref = config.stand_leg_length
        self.roll_ref = 0.0
        self.yaw_ref = 0.0
        self.dyaw_ref = 0.0

        # 给 telemetry 用，记录最近一次 LQR 输出。
        self.last_common_wheel_torque = 0.0
        self.last_common_hip_torque = 0.0
        self.jump_leg_length_slope = Slope(
            default_val=config.stand_leg_length,
            path=0.001,
        )

    def update(self, cmd, motor_feedback, imu_feedback):
        """每个控制周期调用一次，返回机器人统一坐标下的六路电机力矩。"""
        if self._has_invalid_feedback(motor_feedback, imu_feedback):
            self._set_fault("传感器数据包含 NaN 或无穷大")
            return self._zero_command()

        try:
            self.update_feedback(motor_feedback, imu_feedback)
        except (ValueError, ZeroDivisionError) as error:
            self._set_fault(str(error))
            return self._zero_command()

        self.handle_fsm(cmd, imu_feedback)
        return self.run_state_control(cmd, imu_feedback)

    def update_feedback(self, motor_feedback, imu_feedback):
        velocity = motor_feedback.velocity

        # 五连杆正运动学
        self.left_leg.solve(motor_feedback)
        self.right_leg.solve(motor_feedback)

        # 里程计。速度观测来自左右轮速平均，yaw 单位为 rad。
        average_wheel_velocity = 0.5 * (velocity["left_wheel"] + velocity["right_wheel"]) * self.config.wheel_radius
        average_x, average_dx = self.odometry.update(
            imu_feedback.quaternion,
            imu_feedback.acceleration,
            average_wheel_velocity,
            imu_feedback.total_yaw,
        )

        # LQR
        average_local_leg_angle = 0.5 * (
            self.left_leg.vmc.phi + self.right_leg.vmc.phi - math.pi
        )
        average_local_leg_rate = 0.5 * (
            self.left_leg.phi_rate + self.right_leg.phi_rate
        )

        theta_l = average_local_leg_angle + imu_feedback.pitch
        dtheta_l = average_local_leg_rate + imu_feedback.gyro_pitch

        self.average_leg_length = 0.5 * (
            self.left_leg.vmc.length + self.right_leg.vmc.length
        )
        self.observedX[:] = [
            average_x,
            average_dx,
            theta_l,
            dtheta_l,
            imu_feedback.pitch,
            imu_feedback.gyro_pitch,
        ]

#状态机

    def handle_fsm(self, cmd, imu_feedback):
        #处理状态切换
        if self.state == ControllerState.FAULT:
            return

        if not cmd.move_enabled:
            self._change_state(ControllerState.DISABLED)
            return

        if self.state == ControllerState.DISABLED:
            self._change_state(ControllerState.STAND)

        if cmd.jump and self.state in (
            ControllerState.STAND,
            ControllerState.NORMAL,
            ControllerState.SPIN,
        ):
            self.jump_state = JumpState.PREPARE
            self.jump_leg_length_slope.set_default(self.average_leg_length)
            self._change_state(ControllerState.JUMP)
            return

        if self.state == ControllerState.JUMP:
            self.handle_jump_fsm(cmd, imu_feedback)
            return

        if cmd.spin:
            self._change_state(ControllerState.SPIN)
            return

        if self.state == ControllerState.SPIN and not cmd.spin:
            self._change_state(ControllerState.NORMAL)
            return

        yaw_error = cmd.yaw_ref - imu_feedback.total_yaw
        normal_active = (
            abs(cmd.v_ref) >= 0.005
            or abs(cmd.dyaw_ref) >= 0.005
            or abs(yaw_error) >= 0.005
        )

        if self.state == ControllerState.STAND and normal_active:
            self._change_state(ControllerState.NORMAL)
            return

        if self.state == ControllerState.NORMAL and not normal_active:
            self._change_state(ControllerState.STAND)

    def handle_jump_fsm(self, cmd, imu_feedback):
        """A single jump trigger runs the complete leg-length sequence."""
        average_leg_length = 0.5 * (
            self.left_leg.vmc.length + self.right_leg.vmc.length
        )

        if self.jump_state == JumpState.PREPARE:
            if self.jump_leg_length_slope.check_reached():
                self.jump_state = JumpState.EXTENDING
        elif self.jump_state == JumpState.EXTENDING:
            if average_leg_length >= self.left_leg.jump_extend_len - 0.005:
                self.jump_state = JumpState.IN_AIR
        elif self.jump_state == JumpState.IN_AIR:
            if average_leg_length <= self.left_leg.jump_air_to_landing_len:
                self.jump_leg_length_slope.set_default(average_leg_length)
                self.jump_state = JumpState.LANDING
        elif self.jump_state == JumpState.LANDING:
            if (
                average_leg_length >= self.left_leg.jump_landing_len - 0.005
                and abs(self.left_leg.length_rate) < 0.05
                and abs(self.right_leg.length_rate) < 0.05
            ):
                self.jump_state = JumpState.PREPARE
                self._change_state(ControllerState.NORMAL)
        else:
            self.jump_state = JumpState.PREPARE
            self._change_state(ControllerState.NORMAL)

    def run_state_control(self, cmd, imu_feedback):
        """根据当前 FSM 状态调用对应控制算法。"""
        if self.state == ControllerState.DISABLED:
            return self._zero_command()
        if self.state == ControllerState.FAULT:
            return self._zero_command()
        if self.state == ControllerState.STAND:
            return self.map_to_motors(self.run_stand_control(cmd, imu_feedback))
        if self.state == ControllerState.NORMAL:
            return self.map_to_motors(self.run_normal_control(cmd, imu_feedback))
        if self.state == ControllerState.SPIN:
            return self.map_to_motors(self.run_spin_control(cmd, imu_feedback))
        if self.state == ControllerState.JUMP:
            return self.map_to_motors(self.run_jump_control(cmd, imu_feedback))

        self._set_fault("未知控制器状态：" + str(self.state))
        return self._zero_command()

    # ==================== 各状态控制算法 ====================

    def run_stand_control(self, cmd, imu_feedback):
        return self.run_normal_control(cmd, imu_feedback)

    def run_normal_control(self, cmd, imu_feedback):
        # 更新cmd
        self.refX[:] = [
            cmd.x_ref,
            cmd.v_ref,
            0.0,
            0.0,
            0.0,
            0.0,
        ]
        self.leg_length_ref = cmd.leg_length_ref
        self.roll_ref = cmd.roll_ref
        self.yaw_ref = cmd.yaw_ref
        self.dyaw_ref = cmd.dyaw_ref

        # 腿长控制，Roll
        roll_correction = self.roll_pid.update(
            measurement=imu_feedback.roll,
            target=self.roll_ref,
        )
        left_target = float(np.clip(
            self.leg_length_ref - roll_correction,
            self.config.min_leg_length,
            self.config.max_leg_length,
        ))
        right_target = float(np.clip(
            self.leg_length_ref + roll_correction,
            self.config.min_leg_length,
            self.config.max_leg_length,
        ))

        left_force = self.left_leg.length_control(left_target)
        right_force = self.right_leg.length_control(right_target)

        #总轮速
        common_wheel_torque, common_hip_torque = self.lqr.calculate(
            self.observedX,
            self.refX,
            self.average_leg_length,
        )
        common_wheel_torque = float(common_wheel_torque)
        common_hip_torque = float(common_hip_torque)
        self.last_common_wheel_torque = common_wheel_torque
        self.last_common_hip_torque = common_hip_torque

        # 左右腿角同步
        leg_angle_error = self.left_leg.vmc.phi - self.right_leg.vmc.phi
        leg_sync_torque = self.phi_sync_pid.update(
            measurement=leg_angle_error,
            target=0.0,
        )

        yaw_torque = self.yaw_pid.update(
            measurement=imu_feedback.total_yaw,
            target=self.yaw_ref,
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

    def run_spin_control(self, cmd, imu_feedback):
        # 更新cmd
        self.refX[:] = [
            cmd.x_ref,
            cmd.v_ref,
            0.0,
            0.0,
            0.0,
            0.0,
        ]

        self.lqr.reset()

        self.leg_length_ref = cmd.leg_length_ref
        self.roll_ref = cmd.roll_ref
        self.yaw_ref = cmd.yaw_ref
        self.dyaw_ref = cmd.dyaw_ref

        # 腿长控制，Roll
        roll_correction = self.roll_pid.update(
            measurement=imu_feedback.roll,
            target=self.roll_ref,
        )
        left_target = float(np.clip(
            self.leg_length_ref - roll_correction,
            self.config.min_leg_length,
            self.config.max_leg_length,
        ))
        right_target = float(np.clip(
            self.leg_length_ref + roll_correction,
            self.config.min_leg_length,
            self.config.max_leg_length,
        ))

        left_force = self.left_leg.length_control(left_target)
        right_force = self.right_leg.length_control(right_target)

        #总轮速
        common_wheel_torque, common_hip_torque = self.lqr.calculate(
            self.observedX,
            self.refX,
            self.average_leg_length,
        )
        common_wheel_torque = float(common_wheel_torque)
        common_hip_torque = float(common_hip_torque)
        self.last_common_wheel_torque = common_wheel_torque
        self.last_common_hip_torque = common_hip_torque

        # 左右腿角同步
        leg_angle_error = self.left_leg.vmc.phi - self.right_leg.vmc.phi
        leg_sync_torque = self.phi_sync_pid.update(
            measurement=leg_angle_error,
            target=0.0,
        )

        yaw_torque = self.yaw_spd_pid.update(
            measurement=imu_feedback.gyro_yaw,
            target=self.dyaw_ref,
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

        

    def run_jump_control(self, cmd, imu_feedback):
        """JUMP 大状态算法入口，小状态由 self.jump_state 区分。"""
        if self.jump_state == JumpState.PREPARE:
            leg_length_ref = self.jump_leg_length_slope.update_val(
                self.left_leg.jump_prepare_len
            )
        elif self.jump_state == JumpState.EXTENDING:
            leg_length_ref = self.left_leg.jump_extend_len
        elif self.jump_state == JumpState.IN_AIR:
            leg_length_ref = self.left_leg.jump_inair_len
        elif self.jump_state == JumpState.LANDING:
            leg_length_ref = self.jump_leg_length_slope.update_val(
                self.left_leg.jump_landing_len
            )
        else:
            leg_length_ref = cmd.leg_length_ref

        self.refX[:] = [
            cmd.x_ref,
            cmd.v_ref,
            0.0,
            0.0,
            0.0,
            0.0,
        ]
        self.leg_length_ref = leg_length_ref
        self.roll_ref = cmd.roll_ref
        self.yaw_ref = cmd.yaw_ref
        self.dyaw_ref = cmd.dyaw_ref

        roll_correction = self.roll_pid.update(
            measurement=imu_feedback.roll,
            target=self.roll_ref,
        )
        left_target = float(np.clip(
            self.leg_length_ref - roll_correction,
            self.config.min_leg_length,
            self.config.max_leg_length,
        ))
        right_target = float(np.clip(
            self.leg_length_ref + roll_correction,
            self.config.min_leg_length,
            self.config.max_leg_length,
        ))
        if self.jump_state == JumpState.PREPARE:
            left_force = self.left_leg.length_control(left_target)
            right_force = self.right_leg.length_control(right_target)
        else:
            left_force = self.left_leg.jump_len_control(left_target)
            right_force = self.right_leg.jump_len_control(right_target)

        common_wheel_torque, common_hip_torque = self.lqr.calculate(
            self.observedX,
            self.refX,
            self.average_leg_length,
        )
        common_wheel_torque = float(common_wheel_torque)
        common_hip_torque = float(common_hip_torque)
        self.last_common_wheel_torque = common_wheel_torque
        self.last_common_hip_torque = common_hip_torque

        leg_angle_error = self.left_leg.vmc.phi - self.right_leg.vmc.phi
        leg_sync_torque = self.phi_sync_pid.update(
            measurement=leg_angle_error,
            target=0.0,
        )
        yaw_torque = self.yaw_pid.update(
            measurement=imu_feedback.total_yaw,
            target=self.yaw_ref,
        )

        left_wheel_torque = 0.5 * common_wheel_torque + yaw_torque
        right_wheel_torque = 0.5 * common_wheel_torque - yaw_torque
        if self.jump_state == JumpState.IN_AIR:
            left_wheel_torque = 0.0
            right_wheel_torque = 0.0

        return {
            "left_force": left_force,
            "right_force": right_force,
            "left_virtual_hip_torque": 0.5 * common_hip_torque + leg_sync_torque,
            "right_virtual_hip_torque": 0.5 * common_hip_torque - leg_sync_torque,
            "left_wheel_torque": left_wheel_torque,
            "right_wheel_torque": right_wheel_torque,
        }

    def map_to_motors(self, virtual_cmd):
        #映射为六路电机力矩
        left_hip_1, left_hip_4, left_wheel = self.left_leg.torque_control(
            virtual_cmd["left_force"],
            virtual_cmd["left_virtual_hip_torque"],
            virtual_cmd["left_wheel_torque"],
        )
        right_hip_1, right_hip_4, right_wheel = self.right_leg.torque_control(
            virtual_cmd["right_force"],
            virtual_cmd["right_virtual_hip_torque"],
            virtual_cmd["right_wheel_torque"],
        )

        hip_limit = self.config.hip_torque_limit
        wheel_limit = self.config.wheel_torque_limit

    #发送指令给电机
        motor_cmd = MotorTorqueCommand(
            right_phi1=float(np.clip(right_hip_1, -hip_limit, hip_limit)),
            right_phi4=float(np.clip(right_hip_4, -hip_limit, hip_limit)),
            left_phi1=float(np.clip(left_hip_1, -hip_limit, hip_limit)),
            left_phi4=float(np.clip(left_hip_4, -hip_limit, hip_limit)),
            right_wheel=float(np.clip(
                right_wheel,
                -wheel_limit,
                wheel_limit,
            )),
            left_wheel=float(np.clip(
                left_wheel,
                -wheel_limit,
                wheel_limit,
            )),
        )
        return motor_cmd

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

        if self.previous_state == ControllerState.JUMP and new_state != ControllerState.JUMP:
            self.jump_state = JumpState.PREPARE

    def _set_fault(self, reason):
        self.fault_reason = str(reason)
        self._change_state(ControllerState.FAULT)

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

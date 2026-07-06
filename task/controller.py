"""整车控制器最小状态机框架。
1. 左右五连杆反馈和里程计；
2. 左右腿平均状态进入一个共模 LQR；
3. 腿长/Roll、腿角同步和 Yaw 作为差模控制；
4. 左右 VMC 将虚拟力映射成髋电机力矩；
5. 输出机器人统一坐标下的电机力矩。
"""

import math
import numpy as np

from model.types import MotorTorqueCommand
from task.odom import Odometry
from task.vmc import FiveBarVMC


class ControllerState:
    DISABLED = "disabled"
    STAND = "stand" #站起来
    NORMAL = "normal"
    FAULT = "fault"


class RobotController:
    def __init__(self, config):
        self.config = config
        self.state = ControllerState.DISABLED
        self.previous_state = ControllerState.DISABLED
        self.fault_reason = ""

        self.left_vmc = FiveBarVMC(config)
        self.right_vmc = FiveBarVMC(config)
        self.left_odometry = Odometry(config.wheel_radius)
        self.right_odometry = Odometry(config.wheel_radius)

        # 整车等效反馈。
        self.observed_state = np.zeros(6)
        self.average_leg_length = 0.0
        self.left_leg_length_rate = 0.0
        self.right_leg_length_rate = 0.0
        self.left_phi_rate = 0.0
        self.right_phi_rate = 0.0

        # 后续状态机和控制算法会使用的参考值。
        self.target_velocity = 0.0
        self.target_leg_length = config.min_leg_length
        self.position_reference = 0.0
        self.position_hold_enabled = False

        # 数值差分历史。
        self.last_left_length = None
        self.last_right_length = None
        self.last_left_phi = None
        self.last_right_phi = None

    def request_state(self, new_state):
        """外部请求状态切换。FAULT 只能通过 reset_fault() 离开。"""
        valid_states = (
            ControllerState.DISABLED,
            ControllerState.STAND,
            ControllerState.NORMAL,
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

    def update(self, command, motor_feedback, imu_feedback):
        """每周期调用一次；输入输出均采用机器人统一坐标。"""
        if self._has_invalid_feedback(motor_feedback, imu_feedback):
            self._set_fault("传感器数据包含 NaN 或无穷大")
            return self._zero_command()

        try:
            self._update_feedback(motor_feedback, imu_feedback)
        except (ValueError, ZeroDivisionError) as error:
            self._set_fault(str(error))
            return self._zero_command()

        if self.state == ControllerState.DISABLED:
            return self._run_disabled(command, motor_feedback, imu_feedback)
        if self.state == ControllerState.STAND:
            return self._run_stand(command, motor_feedback, imu_feedback)
        if self.state == ControllerState.NORMAL:
            return self._run_normal(command, motor_feedback, imu_feedback)

        return self._run_fault(command, motor_feedback, imu_feedback)

    def _update_feedback(self, motor_feedback, imu_feedback):
        """使用统一坐标反馈更新 VMC、里程计和整车状态。"""
        position = motor_feedback.position
        velocity = motor_feedback.velocity

        self.left_vmc.resolve(position["left_phi1"], position["left_phi4"])
        self.right_vmc.resolve(position["right_phi1"], position["right_phi4"])

        left_x, left_dx = self.left_odometry.update(
            position["left_wheel"],
            velocity["left_wheel"],
        )
        right_x, right_dx = self.right_odometry.update(
            position["right_wheel"],
            velocity["right_wheel"],
        )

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

        average_x = 0.5 * (left_x + right_x)
        average_dx = 0.5 * (left_dx + right_dx)
        average_local_leg_angle = 0.5 * (
            self.left_vmc.phi + self.right_vmc.phi - math.pi
        )
        average_local_leg_rate = 0.5 * (
            self.left_phi_rate + self.right_phi_rate
        )

        # 参考 C++：VMC 给出机身局部腿角，再与机身 pitch 合成世界腿角。
        theta_l = average_local_leg_angle + imu_feedback.pitch
        dtheta_l = average_local_leg_rate + imu_feedback.gyro_pitch

        self.average_leg_length = 0.5 * (
            self.left_vmc.length + self.right_vmc.length
        )
        self.observed_state[:] = [
            average_x,
            average_dx,
            theta_l,
            dtheta_l,
            imu_feedback.pitch,
            imu_feedback.gyro_pitch,
        ]

    def _run_disabled(self, command, motor_feedback, imu_feedback):
        """失能：输出清零，并把位置参考重置到当前位置。"""
        self.position_reference = self.observed_state[0]
        self.position_hold_enabled = False
        return self._zero_command()

    def _run_stand(self, command, motor_feedback, imu_feedback):
        """待机：保留反馈更新，但暂不输出力矩。"""
        return self._zero_command()

    def _run_normal(self, command, motor_feedback, imu_feedback):
        """平衡模式的固定调用顺序；各计算方法等待你实现。"""
        self._update_references(command, motor_feedback, imu_feedback)

        left_force, right_force = self._calculate_leg_forces(
            command,
            motor_feedback,
            imu_feedback,
        )
        common_wheel_torque, common_hip_torque = self._calculate_common_lqr(
            command,
            motor_feedback,
            imu_feedback,
        )
        leg_sync_torque = self._calculate_leg_sync_torque(
            command,
            motor_feedback,
            imu_feedback,
        )
        yaw_torque = self._calculate_yaw_torque(
            command, motor_feedback, imu_feedback
        )

        # C++ 的共模/差模分配方式。
        left_virtual_hip_torque = 0.5 * common_hip_torque + leg_sync_torque
        right_virtual_hip_torque = 0.5 * common_hip_torque - leg_sync_torque
        left_wheel_torque = 0.5 * common_wheel_torque + yaw_torque
        right_wheel_torque = 0.5 * common_wheel_torque - yaw_torque

        return self._compose_motor_command(
            left_force,
            right_force,
            left_virtual_hip_torque,
            right_virtual_hip_torque,
            left_wheel_torque,
            right_wheel_torque,
        )

    def _run_fault(self, command, motor_feedback, imu_feedback):
        """故障：当前最小框架直接清零全部输出。"""
        return self._zero_command()

    def _update_references(self, command, motor_feedback, imu_feedback):
        """TODO：速度斜坡、停车位置保持、目标腿长和姿态参考。"""
        self.target_velocity = command.velocity
        self.target_leg_length = command.leg_length

    def _calculate_leg_forces(self, command, motor_feedback, imu_feedback):
        """TODO：Roll 差模 + 左右腿长 PD，返回 F_left、F_right。"""
        return 0.0, 0.0

    def _calculate_common_lqr(self, command, motor_feedback, imu_feedback):
        """TODO：整车六维 LQR，返回总轮力矩和总虚拟髋力矩。"""
        return 0.0, 0.0

    def _calculate_leg_sync_torque(self, command, motor_feedback, imu_feedback):
        """TODO：左右虚拟腿角同步差模控制。"""
        return 0.0

    def _calculate_yaw_torque(self, command, motor_feedback, imu_feedback):
        """TODO：Yaw 差动轮力矩控制。"""
        return 0.0

    def _compose_motor_command(
        self,
        left_force,
        right_force,
        left_virtual_hip_torque,
        right_virtual_hip_torque,
        left_wheel_torque,
        right_wheel_torque,
    ):
        """完成 VMC 映射，返回机器人统一坐标下的六路力矩。"""
        left_hip_1, left_hip_4 = self.left_vmc.virtual_to_motor_torque(
            left_force,
            left_virtual_hip_torque,
        )
        right_hip_1, right_hip_4 = self.right_vmc.virtual_to_motor_torque(
            right_force,
            right_virtual_hip_torque,
        )

        return MotorTorqueCommand(
            right_phi1=right_hip_1,
            right_phi4=right_hip_4,
            left_phi1=left_hip_1,
            left_phi4=left_hip_4,
            right_wheel=right_wheel_torque,
            left_wheel=left_wheel_torque,
        )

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

    def _differentiate(self, value, previous_value, angle):
        if previous_value is None:
            return 0.0
        change = value - previous_value
        if angle:
            change = (change + math.pi) % (2.0 * math.pi) - math.pi
        return change / self.config.dt

    @staticmethod
    def _has_invalid_feedback(motor_feedback, imu_feedback):
        values = list(motor_feedback.position.values())
        values += list(motor_feedback.velocity.values())
        values += [
            imu_feedback.roll,
            imu_feedback.pitch,
            imu_feedback.yaw,
            imu_feedback.gyro_roll,
            imu_feedback.gyro_pitch,
            imu_feedback.gyro_yaw,
        ]
        return not all(math.isfinite(float(value)) for value in values)

    @staticmethod
    def _zero_command():
        return MotorTorqueCommand()

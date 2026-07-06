"""五连杆正运动学和 VMC 力矩映射。

统一使用以下 VMC 局部坐标：

* 从左腿外侧观察：向左为 x 正方向，向下为 y 正方向；
* 两个髋关节中点为原点；
* Hip1/joint4 位于左侧 E 点，即 (+L5/2, 0)； (L5为髋间距，L/2 = d)
* Hip2/joint1 位于右侧 A 点，即 (-L5/2, 0)；
* phi1、phi4 从 x 正方向开始，逆时针增加。

电机接口输出的反馈已经符合上述定义；VMC 不关心反馈来自仿真还是真机，
也不判断左右腿或添加方向负号。
几何参数来自 config/robot_config.py。
"""

import math
import numpy as np

from config.robot_config import RobotConfig


class FiveBarVMC:
    def __init__(self, robot_config=None):
        if robot_config is None:
            robot_config = RobotConfig()

        geometry = robot_config.leg

        # 五连杆几何参数
        self.L1 = geometry.upper_1
        self.L2 = geometry.lower_1
        self.L3 = geometry.lower_2
        self.L4 = geometry.upper_2
        self.L5 = geometry.hip_spacing

        self.epsilon = 1e-8

        # 运动学计算结果
        self.phi1 = 0.0
        self.phi4 = 0.0
        self.U2 = 0.0
        self.U3 = 0.0
        self.phi = 0.0
        self.length = 0.0

        self.CoorB = np.zeros(2)
        self.CoorC = np.zeros(2)
        self.CoorD = np.zeros(2)

        self.J_mat = np.zeros((2, 2))
        self.JT_mat = np.zeros((2, 2))
        self.JT_inv_mat = np.zeros((2, 2))

    def resolve(self, phi1, phi4):
        """根据已经转换到 VMC 坐标系的两个主动关节角求姿态。"""
        self.phi1 = float(phi1)
        self.phi4 = float(phi4)

        sin1 = math.sin(self.phi1)
        cos1 = math.cos(self.phi1)
        sin4 = math.sin(self.phi4)
        cos4 = math.cos(self.phi4)

        # 图中 phi1 对应右侧 Hip2(A)，A 的坐标为 (-L5/2, 0)。
        self.CoorB[0] = -self.L5 / 2.0 + self.L1 * cos1
        self.CoorB[1] = self.L1 * sin1

        # 图中 phi4 对应左侧 Hip1(E)，E 的坐标为 (+L5/2, 0)。
        self.CoorD[0] = self.L5 / 2.0 + self.L4 * cos4
        self.CoorD[1] = self.L4 * sin4

        xdb = self.CoorD[0] - self.CoorB[0]
        ydb = self.CoorD[1] - self.CoorB[1]
        length_bd = math.sqrt(xdb * xdb + ydb * ydb)

        # 由三角形 B-C-D 求被动关节 U2。
        A0 = 2.0 * self.L2 * xdb
        B0 = 2.0 * self.L2 * ydb
        C0 = self.L2 * self.L2 + length_bd * length_bd - self.L3 * self.L3

        sqrt_value = A0 * A0 + B0 * B0 - C0 * C0

        if sqrt_value < -self.epsilon:
            raise ValueError("当前电机角度对应的五连杆没有实数解")

        if sqrt_value < 0.0:
            sqrt_value = 0.0

        # 选择图中 C 点位于两个髋关节下方（局部 y>0）的装配分支。
        numerator = B0 + math.sqrt(sqrt_value)
        denominator = A0 + C0
        self.U2 = 2.0 * math.atan2(numerator, denominator)

        # C 是两个下连杆的汇合点，也就是轮轴位置。
        self.CoorC[0] = self.CoorB[0] + self.L2 * math.cos(self.U2)
        self.CoorC[1] = self.CoorB[1] + self.L2 * math.sin(self.U2)

        # D 到 C 的方向角。
        self.U3 = math.atan2(
            self.CoorC[1] - self.CoorD[1],
            self.CoorC[0] - self.CoorD[0],
        )

        # 坐标原点就是两个主动关节的中点。
        virtual_leg_x = self.CoorC[0]
        virtual_leg_y = self.CoorC[1]

        self.phi = math.atan2(virtual_leg_y, virtual_leg_x)
        self.length = math.sqrt(
            virtual_leg_x * virtual_leg_x
            + virtual_leg_y * virtual_leg_y
        )

        if self.length < self.epsilon:
            raise ValueError("虚拟腿长过小，无法计算雅可比矩阵")

        self.calculate_jacobian()

        return self.length, self.phi

    # 保留一个与原 C++ 接口接近的名字，便于逐行对照。
    def Resolve(self, phi1, phi4):
        return self.resolve(phi1, phi4)

    def calculate_jacobian(self):
        """计算 J、J 的转置以及 J 转置的逆矩阵。"""
        sin32 = math.sin(self.U3 - self.U2)

        if abs(sin32) < self.epsilon:
            raise ValueError("五连杆接近奇异位置：sin(U3-U2) 接近 0")

        sin12 = math.sin(self.phi1 - self.U2)
        sin34 = math.sin(self.U3 - self.phi4)
        cos03 = math.cos(self.phi - self.U3)
        cos02 = math.cos(self.phi - self.U2)
        sin03 = math.sin(self.phi - self.U3)
        sin02 = math.sin(self.phi - self.U2)

        # J 将电机角速度映射为虚拟腿速度。
        self.J_mat[0, 0] = self.L1 * sin03 * sin12 / sin32
        self.J_mat[0, 1] = self.L4 * sin02 * sin34 / sin32

        self.J_mat[1, 0] = (
            self.L1 * cos03 * sin12
            / (sin32 * self.length)
        )
        self.J_mat[1, 1] = (
            self.L4 * cos02 * sin34
            / (sin32 * self.length)
        )

        self.JT_mat = self.J_mat.T.copy()

        determinant = (
            self.JT_mat[0, 0] * self.JT_mat[1, 1]
            - self.JT_mat[0, 1] * self.JT_mat[1, 0]
        )

        if abs(determinant) < self.epsilon:
            raise ValueError("J 的转置矩阵不可逆")

        self.JT_inv_mat[0, 0] = self.JT_mat[1, 1] / determinant
        self.JT_inv_mat[0, 1] = -self.JT_mat[0, 1] / determinant
        self.JT_inv_mat[1, 0] = -self.JT_mat[1, 0] / determinant
        self.JT_inv_mat[1, 1] = self.JT_mat[0, 0] / determinant

    def virtual_to_motor_torque(self, axial_force, virtual_torque):
        """输出 VMC 坐标系下的两个主动关节力矩。"""
        virtual_force = np.array([axial_force, virtual_torque])
        motor_torque = np.dot(self.JT_mat, virtual_force)
        return motor_torque[0], motor_torque[1]

    def motor_torque_to_virtual(self, motor_torque_1, motor_torque_2):
        """根据两个电机力矩反算虚拟腿轴向力和虚拟髋力矩。"""
        motor_torque = np.array([motor_torque_1, motor_torque_2])
        virtual_force = np.dot(self.JT_inv_mat, motor_torque)
        return virtual_force[0], virtual_force[1]


# if __name__ == "__main__":
#     vmc = FiveBarVMC()

#     # 示例角度只用于检查程序能否完成计算。
#     length, phi = vmc.resolve(phi1=2.0, phi4=1.0)

#     print("L0 =", length, "m")
#     print("phi =", phi, "rad")
#     print("C =", vmc.CoorC)
#     print("J =")
#     print(vmc.J_mat)
#     print("JT =")
#     print(vmc.JT_mat)

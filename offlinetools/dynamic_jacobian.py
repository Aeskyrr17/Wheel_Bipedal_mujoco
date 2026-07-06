"""把符号 A、B 转换成可重复调用的数值函数。"""

import numpy as np
import sympy as sp

from symbolic_dynamics import build_symbolic_ab


_A_FUNCTION = None
_B_FUNCTION = None


REQUIRED_FIXED_PARAMETERS = [
    "gravity",
    "wheel_mass",
    "leg_mass",
    "body_mass",
    "wheel_radius",
    "body_com_offset",
    "wheel_inertia",
    "body_inertia",
]

REQUIRED_LEG_PARAMETERS = [
    "leg_com_from_wheel",
    "leg_com_from_body",
    "leg_inertia",
]


def prepare_numeric_functions():
    """只执行一次符号推导，随后缓存数值 A、B 函数。"""
    global _A_FUNCTION
    global _B_FUNCTION

    if _A_FUNCTION is not None:
        return

    A_symbolic, B_symbolic, parameter_symbols = build_symbolic_ab()

    _A_FUNCTION = sp.lambdify(parameter_symbols, A_symbolic, "numpy")
    _B_FUNCTION = sp.lambdify(parameter_symbols, B_symbolic, "numpy")


def check_parameters(parameters, required_names):
    for name in required_names:
        if name not in parameters:
            raise KeyError("缺少动力学参数：" + name)


def calculate_ab(fixed_parameters, leg_parameters):
    """根据 XML 固定参数和当前腿长参数计算连续时间 A、B。

    fixed_parameters 需要提供：
        gravity, wheel_mass, leg_mass, body_mass, wheel_radius,
        body_com_offset, wheel_inertia, body_inertia

    leg_parameters 需要提供：
        leg_com_from_wheel, leg_com_from_body, leg_inertia
    """
    check_parameters(fixed_parameters, REQUIRED_FIXED_PARAMETERS)
    check_parameters(leg_parameters, REQUIRED_LEG_PARAMETERS)
    prepare_numeric_functions()

    values = [
        fixed_parameters["gravity"],
        fixed_parameters["wheel_mass"],
        fixed_parameters["leg_mass"],
        fixed_parameters["body_mass"],
        fixed_parameters["wheel_radius"],
        leg_parameters["leg_com_from_wheel"],
        leg_parameters["leg_com_from_body"],
        fixed_parameters["body_com_offset"],
        fixed_parameters["wheel_inertia"],
        leg_parameters["leg_inertia"],
        fixed_parameters["body_inertia"],
    ]

    A = np.asarray(_A_FUNCTION(*values), dtype=float)
    B = np.asarray(_B_FUNCTION(*values), dtype=float)

    if A.shape != (6, 6):
        raise ValueError("A 矩阵尺寸不是 6x6")
    if B.shape != (6, 2):
        raise ValueError("B 矩阵尺寸不是 6x2")
    if not np.all(np.isfinite(A)):
        raise ValueError("A 矩阵包含 NaN 或无穷大")
    if not np.all(np.isfinite(B)):
        raise ValueError("B 矩阵包含 NaN 或无穷大")

    return A, B


def load_fixed_parameters(npz_path):
    """从 robot_param_cal.py 生成的 npz 建立固定参数入口。

    当前单腿平面模型沿用原工程约定：单侧腿质量取全部八根腿杆
    总质量的一半；机身质量使用完整 torso 等效质量。
    body_com_offset 当前读取 npz 的 com_offset，后续若重新计算真实
    髋关节到机身质心距离，只需替换该字段，不需要修改动力学代码。
    """
    saved = np.load(npz_path)

    torso_inertia = np.asarray(saved["torso_inertia"], dtype=float)

    parameters = {
        "gravity": 9.81,
        "wheel_mass": float(saved["wheel_mass"]),
        "leg_mass": float(saved["pendulum_mass"]) / 2.0,
        "body_mass": float(saved["torso_mass"]),
        "wheel_radius": float(saved["wheel_radius"]),
        "body_com_offset": float(saved["com_offset"]),
        "wheel_inertia": float(saved["wheel_inertia"]),
        "body_inertia": float(torso_inertia[1]),
    }

    return parameters

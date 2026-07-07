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
    """从 robot_param_cal.py 生成的 npz 建立整车共模 LQR 参数入口。

    本模型的输入是整车共模总力矩：
        tau_w = 左右轮力矩之和
        tau_l = 左右虚拟髋力矩之和

    因此固定参数也全部使用整车等效量：
        wheel_mass / wheel_inertia = 左右两个轮子的总和；
        leg_mass                  = 左右两套腿部连杆的总质量；
        body_mass / body_inertia  = 完整机身刚性总成，只计算一次；
        body_com_offset           = 髋关节中点到机身组合质心的有符号距离。
    """
    saved = np.load(npz_path)

    required_new_fields = [
        "wheel_mass",
        "leg_mass",
        "body_mass",
        "wheel_radius",
        "body_com_offset",
        "wheel_inertia",
        "body_inertia",
        "single_wheel_mass",
        "single_wheel_inertia",
        "legacy_body_com_offset",
        "legacy_torso_inertia",
    ]
    for name in required_new_fields:
        if name not in saved.files:
            raise KeyError(
                "robot_params.npz 缺少字段 "
                + name
                + "，请先运行 offlinetools/robot_param_cal.py 重新生成参数"
            )

    legacy_torso_inertia = np.asarray(
        saved["legacy_torso_inertia"],
        dtype=float,
    )

    parameters = {
        "gravity": 9.81,
        "wheel_mass": float(saved["wheel_mass"]),
        "leg_mass": float(saved["leg_mass"]),
        "body_mass": float(saved["body_mass"]),
        "wheel_radius": float(saved["wheel_radius"]),
        "body_com_offset": float(saved["body_com_offset"]),
        "wheel_inertia": float(saved["wheel_inertia"]),
        "body_inertia": float(saved["body_inertia"]),

        # 以下字段只用于离线报告，calculate_ab() 不读取。
        "single_wheel_mass": float(saved["single_wheel_mass"]),
        "single_wheel_inertia": float(saved["single_wheel_inertia"]),
        "legacy_leg_mass": float(saved["leg_mass"]) / 2.0,
        "legacy_body_com_offset": float(saved["legacy_body_com_offset"]),
        "legacy_body_inertia": float(legacy_torso_inertia[1]),
    }

    return parameters

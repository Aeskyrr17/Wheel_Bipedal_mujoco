"""从 MuJoCo XML 提取整车共模 LQR 所需的物理参数。

本文件只负责离线参数计算，不参与实时控制。这里的 LQR 模型定义为：

    m_w, I_w：左右两个轮子的总质量、总滚动轴惯量；
    m_l, I_l：左右两套腿的总质量、等效质心惯量；
    m_b, I_b：完整机身刚性总成的质量、质心 Pitch 惯量；
    d：左右髋关节转轴中点到完整机身质心，在机身竖直轴上的有符号距离。

注意：腿部等效惯量 I_l 随腿长变化，在 offline_lqr_fit.py 中计算。
"""

import os

import mujoco
import numpy as np


BODY_NAMES = [
    "torso",
    "right_limit1",
    "right_limit2",
    "left_limit1",
    "left_limit2",
]

LEG_BODY_NAMES = [
    "right_up_leg_1",
    "right_down_leg_1",
    "right_up_leg_2",
    "right_down_leg_2",
    "left_up_leg_1",
    "left_down_leg_1",
    "left_up_leg_2",
    "left_down_leg_2",
]

WHEEL_BODY_NAMES = [
    "right_wheel",
    "left_wheel",
]

WHEEL_JOINT_NAMES = [
    "right_wheel_torque",
    "left_wheel_torque",
]

HIP_JOINT_NAMES = [
    "joint_right_phi1",
    "joint_right_phi4",
    "joint_left_phi1",
    "joint_left_phi4",
]


def require_id(model, object_type, name):
    """安全版 mj_name2id：名称不存在时立即报错，禁止静默读 -1。"""
    object_id = mujoco.mj_name2id(model, object_type, name)
    if object_id < 0:
        raise ValueError("MuJoCo XML 中找不到对象：" + str(name))
    return object_id


def quaternion_to_matrix(quaternion):
    matrix = np.zeros(9)
    mujoco.mju_quat2Mat(matrix, quaternion)
    return matrix.reshape(3, 3)


def body_inertia_world(model, data, body_id):
    """返回单个 body 绕自身质心的 3x3 世界系惯量张量。"""
    body_rotation_world = data.xmat[body_id].reshape(3, 3)
    inertial_rotation_body = quaternion_to_matrix(model.body_iquat[body_id])
    inertial_rotation_world = body_rotation_world @ inertial_rotation_body

    inertia_local = np.diag(model.body_inertia[body_id])
    return inertial_rotation_world @ inertia_local @ inertial_rotation_world.T


def project_body_inertia_to_axis(model, data, body_id, axis_world):
    axis = np.asarray(axis_world, dtype=float)
    axis = axis / np.linalg.norm(axis)
    inertia = body_inertia_world(model, data, body_id)
    return float(axis @ inertia @ axis)


def combined_mass_com_inertia(model, data, body_names, pitch_axis_world):
    """组合多个 MuJoCo body 的质量、质心和绕组合质心 Pitch 轴惯量。"""
    body_ids = []
    for name in body_names:
        body_ids.append(require_id(model, mujoco.mjtObj.mjOBJ_BODY, name))

    total_mass = 0.0
    weighted_com = np.zeros(3)
    for body_id in body_ids:
        mass = float(model.body_mass[body_id])
        total_mass += mass
        weighted_com += mass * data.xipos[body_id]

    if total_mass <= 0.0:
        raise ValueError("组合 body 质量必须大于 0")

    combined_com = weighted_com / total_mass

    inertia_about_com = np.zeros((3, 3))
    for body_id in body_ids:
        mass = float(model.body_mass[body_id])
        local_inertia = body_inertia_world(model, data, body_id)
        r = data.xipos[body_id] - combined_com
        parallel_axis = mass * (
            np.dot(r, r) * np.eye(3) - np.outer(r, r)
        )
        inertia_about_com += local_inertia + parallel_axis

    pitch_axis = np.asarray(pitch_axis_world, dtype=float)
    pitch_axis = pitch_axis / np.linalg.norm(pitch_axis)
    pitch_inertia = float(pitch_axis @ inertia_about_com @ pitch_axis)

    return total_mass, combined_com, pitch_inertia, body_ids


def average_joint_anchor(model, data, joint_names):
    anchors = []
    for name in joint_names:
        joint_id = require_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        anchors.append(np.array(data.xanchor[joint_id], dtype=float))
    return np.mean(np.asarray(anchors), axis=0)


def calculate_wheel_parameters(model, data):
    wheel_geom_id = require_id(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        "right_wheel_geom",
    )
    wheel_radius = float(model.geom_size[wheel_geom_id][0])

    total_wheel_mass = 0.0
    total_wheel_inertia = 0.0
    single_masses = []
    single_inertias = []

    for index in range(len(WHEEL_BODY_NAMES)):
        body_name = WHEEL_BODY_NAMES[index]
        joint_name = WHEEL_JOINT_NAMES[index]

        body_id = require_id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        joint_id = require_id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)

        mass = float(model.body_mass[body_id])
        rolling_axis = np.asarray(data.xaxis[joint_id], dtype=float)
        inertia = project_body_inertia_to_axis(
            model,
            data,
            body_id,
            rolling_axis,
        )

        total_wheel_mass += mass
        total_wheel_inertia += inertia
        single_masses.append(mass)
        single_inertias.append(inertia)

    return {
        "wheel_radius": wheel_radius,
        "wheel_mass": total_wheel_mass,
        "wheel_inertia": total_wheel_inertia,
        "single_wheel_mass": float(single_masses[0]),
        "single_wheel_inertia": float(single_inertias[0]),
    }


def calculate_leg_mass(model):
    total_leg_mass = 0.0
    for name in LEG_BODY_NAMES:
        body_id = require_id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        total_leg_mass += float(model.body_mass[body_id])
    return total_leg_mass


def calculate_robot_params(xml_path):
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    torso_id = require_id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    torso_rotation = data.xmat[torso_id].reshape(3, 3)

    # 当前 XML upright 姿态下：torso 本体 y 轴为 Pitch 轴，z 轴为机身竖直轴。
    pitch_axis_world = torso_rotation[:, 1]
    body_axis_world = torso_rotation[:, 2]

    body_mass, body_com, body_inertia, body_ids = combined_mass_com_inertia(
        model,
        data,
        BODY_NAMES,
        pitch_axis_world,
    )
    hip_midpoint = average_joint_anchor(model, data, HIP_JOINT_NAMES)
    body_com_offset = float(np.dot(body_com - hip_midpoint, body_axis_world))

    wheel_parameters = calculate_wheel_parameters(model, data)
    leg_mass = calculate_leg_mass(model)

    # 兼容性字段：用于报告旧模型的来源，不再作为新 LQR 模型的输入。
    imu_site_id = require_id(model, mujoco.mjtObj.mjOBJ_SITE, "imu")
    legacy_imu_abs_offset = float(abs(model.site_pos[imu_site_id][2]))
    legacy_torso_inertia = np.array(model.body_inertia[torso_id], dtype=float)

    params = {
        "body_mass": body_mass,
        "body_com": body_com,
        "hip_midpoint": hip_midpoint,
        "body_com_offset": body_com_offset,
        "body_inertia": body_inertia,
        "body_names": np.asarray(BODY_NAMES),
        "wheel_radius": wheel_parameters["wheel_radius"],
        "wheel_mass": wheel_parameters["wheel_mass"],
        "wheel_inertia": wheel_parameters["wheel_inertia"],
        "single_wheel_mass": wheel_parameters["single_wheel_mass"],
        "single_wheel_inertia": wheel_parameters["single_wheel_inertia"],
        "leg_mass": leg_mass,
        "pendulum_mass": leg_mass,
        "legacy_body_com_offset": legacy_imu_abs_offset,
        "legacy_torso_inertia": legacy_torso_inertia,
        "torso_inertia": legacy_torso_inertia,
        "torso_mass": body_mass,
    }

    print("\n整车共模 LQR 参数（来自 XML）：")
    print("  机身 body 列表 =", BODY_NAMES)
    print("  body_mass       = %.9f kg，完整机身刚性总成" % body_mass)
    print("  body_com        =", body_com)
    print("  hip_midpoint    =", hip_midpoint)
    print("  body_com_offset = %.9f m，髋中点到机身质心沿机身 z 轴的有符号距离" % body_com_offset)
    print("  body_inertia    = %.9f kg·m^2，绕组合质心 Pitch 轴" % body_inertia)

    print("\n轮子参数（整车共模）：")
    print("  wheel_mass      = %.9f kg，左右两轮总和" % params["wheel_mass"])
    print("  wheel_inertia   = %.9f kg·m^2，左右两轮滚动轴惯量总和" % params["wheel_inertia"])
    print("  wheel_radius    = %.9f m" % params["wheel_radius"])

    print("\n腿部参数（整车共模）：")
    print("  leg_mass        = %.9f kg，左右两套五连杆总质量" % leg_mass)
    print("  leg_inertia     = 随腿长在 offline_lqr_fit.py 中用 1/12*m_l*L^2 临时近似")

    print("\n旧模型参考值（仅用于对比报告，不作为新 LQR 输入）：")
    print("  single_wheel_mass      = %.9f kg" % params["single_wheel_mass"])
    print("  single_wheel_inertia   = %.9f kg·m^2" % params["single_wheel_inertia"])
    print("  legacy_body_com_offset = %.9f m，旧代码读取 abs(imu site z)" % legacy_imu_abs_offset)
    print("  legacy_torso_inertia   =", legacy_torso_inertia)

    output_dir = os.path.join(os.path.dirname(__file__), "..", "config")
    os.makedirs(output_dir, exist_ok=True)

    filepath = os.path.join(output_dir, "robot_params.npz")
    np.savez(filepath, **params)
    print("\n  [save] " + filepath)
    print("  字段:", list(params.keys()))

    return params


def calc_pendulum_inertia(mp, L0):
    """旧接口兼容：均匀细杆绕自身质心的临时等效惯量。"""
    return mp * (L0 ** 2) / 12.0


if __name__ == "__main__":
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    calculate_robot_params(
        os.path.join(project_root, "assets", "mjcf", "robot.xml")
    )

"""LQR / VMC / MuJoCo 最小诊断实验。

本脚本只做诊断，不修改正式控制参数。

常用命令：

    python3 diagnostics/lqr_diagnostics.py --mode all_static
    python3 diagnostics/lqr_diagnostics.py --mode fixed_balance --steps 1000
    python3 diagnostics/lqr_diagnostics.py --mode pulse_b
    python3 diagnostics/lqr_diagnostics.py --mode odom --steps 1000 --wheel-total 0.1
"""

import argparse
import csv
import math
import os
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.signal import cont2discrete


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "offlinetools"))

from config.robot_config import RobotConfig
from hardware.actuators import MujocoMotorInterface
from hardware.sensors import MujocoImuReader
from model.types import MotorTorqueCommand
from offlinetools.dynamic_jacobian import calculate_ab, load_fixed_parameters
from offlinetools.offline_lqr_fit import Q, R, calculate_leg_parameters
from task.vmc import FiveBarVMC


LOG_DIR = PROJECT_ROOT / "logs" / "diagnostics"
XML_PATH = PROJECT_ROOT / "assets" / "mjcf" / "robot.xml"
PARAMETER_FILE = PROJECT_ROOT / "config" / "robot_params.npz"
COEFFICIENT_FILE = PROJECT_ROOT / "config" / "lqr_poly_coefficients.npz"


def ensure_log_dir():
    os.makedirs(LOG_DIR, exist_ok=True)


def require_id(model, object_type, name):
    object_id = mujoco.mj_name2id(model, object_type, name)
    if object_id < 0:
        raise ValueError("MuJoCo XML 中找不到对象：" + str(name))
    return object_id


def open_model():
    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def write_csv(path, rows):
    rows = list(rows)
    if len(rows) == 0:
        return
    ensure_log_dir()
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def set_freejoint_pitch(model, data, canonical_pitch, canonical_pitch_rate):
    """设置机身 Pitch。

    当前 sensors.py 返回 pitch = -raw_pitch，因此这里为了构造
    canonical_pitch=+0.01，会把 MuJoCo freejoint quaternion 设为 raw -0.01。
    这个函数本身也是诊断对象之一，不把结论硬写进控制器。
    """
    raw_pitch = -float(canonical_pitch)
    half = 0.5 * raw_pitch
    data.qpos[3] = math.cos(half)
    data.qpos[4] = 0.0
    data.qpos[5] = math.sin(half)
    data.qpos[6] = 0.0

    data.qvel[:] = 0.0
    # freejoint qvel 的后三项是角速度。这里先按世界/本体 y 轴写入，
    # 实际 gyro_pitch 的符号由 imu 诊断输出确认。
    data.qvel[4] = -float(canonical_pitch_rate)
    mujoco.mj_forward(model, data)


def reset_nominal_pose(model, data, canonical_pitch=0.0, canonical_pitch_rate=0.0):
    mujoco.mj_resetData(model, data)
    set_freejoint_pitch(model, data, canonical_pitch, canonical_pitch_rate)
    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0
    if canonical_pitch_rate != 0.0:
        data.qvel[4] = -float(canonical_pitch_rate)
    mujoco.mj_forward(model, data)


def get_body_x(model, data, body_name):
    body_id = require_id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    return float(data.xpos[body_id, 0])


def get_body_xvel(model, data, body_name):
    body_id = require_id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    velocity = np.zeros(6)
    mujoco.mj_objectVelocity(
        model,
        data,
        mujoco.mjtObj.mjOBJ_BODY,
        body_id,
        velocity,
        0,
    )
    return float(velocity[3])


def read_full_state(model, data, motors, imu_reader, previous=None):
    config = RobotConfig()
    feedback = motors.read_feedback(data)
    imu = imu_reader.read_feedback(data)

    left_vmc = FiveBarVMC(config)
    right_vmc = FiveBarVMC(config)
    left_vmc.resolve(
        feedback.position["left_phi1"],
        feedback.position["left_phi4"],
    )
    right_vmc.resolve(
        feedback.position["right_phi1"],
        feedback.position["right_phi4"],
    )

    left_rate = left_vmc.J_mat @ np.array([
        feedback.velocity["left_phi1"],
        feedback.velocity["left_phi4"],
    ])
    right_rate = right_vmc.J_mat @ np.array([
        feedback.velocity["right_phi1"],
        feedback.velocity["right_phi4"],
    ])

    left_x_encoder = feedback.position["left_wheel"] * config.wheel_radius
    right_x_encoder = feedback.position["right_wheel"] * config.wheel_radius
    left_dx_encoder = feedback.velocity["left_wheel"] * config.wheel_radius
    right_dx_encoder = feedback.velocity["right_wheel"] * config.wheel_radius

    average_x = 0.5 * (left_x_encoder + right_x_encoder)
    average_dx = 0.5 * (left_dx_encoder + right_dx_encoder)
    average_local_leg_angle = 0.5 * (
        left_vmc.phi + right_vmc.phi - math.pi
    )
    average_local_leg_rate_jacobian = 0.5 * (
        float(left_rate[1]) + float(right_rate[1])
    )

    theta_l = average_local_leg_angle + imu.pitch
    dtheta_l_jacobian = average_local_leg_rate_jacobian + imu.gyro_pitch

    dtheta_l_difference = 0.0
    if previous is not None:
        angle_change = theta_l - previous["theta_l"]
        angle_change = (angle_change + math.pi) % (2.0 * math.pi) - math.pi
        dtheta_l_difference = angle_change / config.dt

    right_wheel_world_x = get_body_x(model, data, "right_wheel")
    left_wheel_world_x = get_body_x(model, data, "left_wheel")
    wheel_center_world_x_average = 0.5 * (
        right_wheel_world_x + left_wheel_world_x
    )

    right_wheel_world_dx = get_body_xvel(model, data, "right_wheel")
    left_wheel_world_dx = get_body_xvel(model, data, "left_wheel")
    wheel_center_world_dx_average = 0.5 * (
        right_wheel_world_dx + left_wheel_world_dx
    )

    torso_world_x = get_body_x(model, data, "torso")
    torso_world_dx = get_body_xvel(model, data, "torso")

    state = {
        "time": float(data.time),
        "x": average_x,
        "dx": average_dx,
        "theta_l": theta_l,
        "dtheta_l": dtheta_l_jacobian,
        "dtheta_l_difference": dtheta_l_difference,
        "theta_b": imu.pitch,
        "dtheta_b": imu.gyro_pitch,
        "left_length": left_vmc.length,
        "right_length": right_vmc.length,
        "average_leg_length": 0.5 * (left_vmc.length + right_vmc.length),
        "left_phi": left_vmc.phi,
        "right_phi": right_vmc.phi,
        "left_phi_rate_jacobian": float(left_rate[1]),
        "right_phi_rate_jacobian": float(right_rate[1]),
        "left_length_rate_jacobian": float(left_rate[0]),
        "right_length_rate_jacobian": float(right_rate[0]),
        "x_encoder_left": left_x_encoder,
        "x_encoder_right": right_x_encoder,
        "x_encoder_average": average_x,
        "dx_encoder_left": left_dx_encoder,
        "dx_encoder_right": right_dx_encoder,
        "dx_encoder_average": average_dx,
        "left_wheel_body_world_x": left_wheel_world_x,
        "right_wheel_body_world_x": right_wheel_world_x,
        "wheel_center_world_x_average": wheel_center_world_x_average,
        "left_wheel_body_world_dx": left_wheel_world_dx,
        "right_wheel_body_world_dx": right_wheel_world_dx,
        "wheel_center_world_dx_average": wheel_center_world_dx_average,
        "torso_world_x": torso_world_x,
        "torso_world_dx": torso_world_dx,
        "imu_roll": imu.roll,
        "imu_pitch": imu.pitch,
        "imu_yaw": imu.yaw,
        "imu_gyro_roll": imu.gyro_roll,
        "imu_gyro_pitch": imu.gyro_pitch,
        "imu_gyro_yaw": imu.gyro_yaw,
    }

    return state, feedback, imu, left_vmc, right_vmc


def calculate_exact_lqr(leg_length, dt):
    fixed_parameters = load_fixed_parameters(PARAMETER_FILE)
    fixed_parameters["gravity"] = RobotConfig().gravity
    leg_parameters = calculate_leg_parameters(leg_length, fixed_parameters)
    A, B = calculate_ab(fixed_parameters, leg_parameters)

    state_count = A.shape[0]
    input_count = B.shape[1]
    C = np.eye(state_count)
    D = np.zeros((state_count, input_count))
    Ad, Bd, unused_C, unused_D, unused_dt = cont2discrete(
        (A, B, C, D),
        dt,
        method="zoh",
    )

    P = solve_discrete_are(Ad, Bd, Q, R)
    K = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
    return A, B, Ad, Bd, K


def calculate_polynomial_k(leg_length):
    coefficients = np.load(COEFFICIENT_FILE)
    lengths = coefficients["leg_lengths"]
    clipped_length = float(np.clip(
        leg_length,
        float(np.min(lengths)),
        float(np.max(lengths)),
    ))
    K = np.zeros((2, 6))
    for input_index in range(2):
        for state_index in range(6):
            K[input_index, state_index] = np.polyval(
                coefficients["coefficients"][input_index, state_index],
                clipped_length,
            )
    return K, clipped_length


def compose_common_command(
    left_vmc,
    right_vmc,
    tau_w_total,
    tau_l_total,
    axial_force_left,
    axial_force_right,
):
    left_virtual_hip = 0.5 * tau_l_total
    right_virtual_hip = 0.5 * tau_l_total
    left_wheel = 0.5 * tau_w_total
    right_wheel = 0.5 * tau_w_total

    left_hip_1, left_hip_4 = left_vmc.virtual_to_motor_torque(
        axial_force_left,
        left_virtual_hip,
    )
    right_hip_1, right_hip_4 = right_vmc.virtual_to_motor_torque(
        axial_force_right,
        right_virtual_hip,
    )

    return MotorTorqueCommand(
        right_phi1=float(right_hip_1),
        right_phi4=float(right_hip_4),
        left_phi1=float(left_hip_1),
        left_phi4=float(left_hip_4),
        right_wheel=float(right_wheel),
        left_wheel=float(left_wheel),
    )


def clamp_command(command, config):
    hip_limit = config.hip_torque_limit
    wheel_limit = config.wheel_torque_limit
    clamped = MotorTorqueCommand(
        right_phi1=float(np.clip(command.right_phi1, -hip_limit, hip_limit)),
        right_phi4=float(np.clip(command.right_phi4, -hip_limit, hip_limit)),
        left_phi1=float(np.clip(command.left_phi1, -hip_limit, hip_limit)),
        left_phi4=float(np.clip(command.left_phi4, -hip_limit, hip_limit)),
        right_wheel=float(np.clip(command.right_wheel, -wheel_limit, wheel_limit)),
        left_wheel=float(np.clip(command.left_wheel, -wheel_limit, wheel_limit)),
    )
    saturated = (
        command.right_phi1 != clamped.right_phi1
        or command.right_phi4 != clamped.right_phi4
        or command.left_phi1 != clamped.left_phi1
        or command.left_phi4 != clamped.left_phi4
        or command.right_wheel != clamped.right_wheel
        or command.left_wheel != clamped.left_wheel
    )
    return clamped, saturated


def command_to_dict(prefix, command):
    return {
        prefix + "right_phi1": command.right_phi1,
        prefix + "right_phi4": command.right_phi4,
        prefix + "left_phi1": command.left_phi1,
        prefix + "left_phi4": command.left_phi4,
        prefix + "right_wheel": command.right_wheel,
        prefix + "left_wheel": command.left_wheel,
    }


def check_dt():
    config = RobotConfig()
    model, data = open_model()
    coefficients = np.load(COEFFICIENT_FILE)
    lqr_dt = float(coefficients["dt"])
    mujoco_dt = float(model.opt.timestep)
    print("dt check:")
    print("  config.dt          =", config.dt)
    print("  lqr coefficient dt =", lqr_dt)
    print("  mujoco timestep    =", mujoco_dt)
    if abs(config.dt - lqr_dt) > 1e-12:
        print("  RESULT: mismatch config.dt vs LQR dt")
    elif abs(config.dt - mujoco_dt) > 1e-12:
        print("  RESULT: mismatch config.dt vs MuJoCo timestep")
    else:
        print("  RESULT: OK")


def print_actuator_info():
    model, data = open_model()
    motors = MujocoMotorInterface()
    motors.bind_model(model)

    print("actuator info:")
    for row in motors.describe_actuators(model):
        print(
            "  index=%d name=%s joint=%s gear=%s"
            % (
                row["actuator_index"],
                row["actuator_name"],
                row["joint_name"],
                np.array2string(row["gear"], precision=6),
            )
        )


def actuator_pulse_test():
    config = RobotConfig()
    model, data = open_model()
    motors = MujocoMotorInterface()
    motors.bind_model(model)

    rows = []
    names = [
        ("right_phi1", "joint_right_phi1", MotorTorqueCommand(right_phi1=0.05)),
        ("right_phi4", "joint_right_phi4", MotorTorqueCommand(right_phi4=0.05)),
        ("left_phi1", "joint_left_phi1", MotorTorqueCommand(left_phi1=0.05)),
        ("left_phi4", "joint_left_phi4", MotorTorqueCommand(left_phi4=0.05)),
        ("right_wheel", "right_wheel_torque", MotorTorqueCommand(right_wheel=0.05)),
        ("left_wheel", "left_wheel_torque", MotorTorqueCommand(left_wheel=0.05)),
    ]

    for actuator_name, joint_name, command in names:
        reset_nominal_pose(model, data)
        joint_id = require_id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        dof_id = int(model.jnt_dofadr[joint_id])
        v0 = float(data.qvel[dof_id])
        motors.write_torque(data, command)
        mujoco.mj_step(model, data)
        v1 = float(data.qvel[dof_id])
        rows.append({
            "actuator_command": actuator_name,
            "joint_name": joint_name,
            "canonical_positive_command": 0.05,
            "joint_velocity_delta": v1 - v0,
            "joint_acceleration_estimate": (v1 - v0) / config.dt,
        })

    output = LOG_DIR / "actuator_pulse.csv"
    write_csv(output, rows)
    print("actuator pulse log:", output)
    for row in rows:
        print(row)


def vmc_jacobian_test(sample_count):
    config = RobotConfig()
    rng = np.random.default_rng(1)
    rows = []

    max_abs_error = 0.0
    max_relative_error = 0.0
    eps = 1e-6

    for index in range(sample_count):
        phi1 = math.pi / 2.0 + rng.uniform(-0.45, 0.45)
        phi4 = math.pi / 2.0 + rng.uniform(-0.45, 0.45)

        vmc = FiveBarVMC(config)
        try:
            vmc.resolve(phi1, phi4)
        except ValueError:
            continue

        numeric = np.zeros((2, 2))
        for joint_index in range(2):
            plus = [phi1, phi4]
            minus = [phi1, phi4]
            plus[joint_index] += eps
            minus[joint_index] -= eps

            vmc_plus = FiveBarVMC(config)
            vmc_minus = FiveBarVMC(config)
            vmc_plus.resolve(plus[0], plus[1])
            vmc_minus.resolve(minus[0], minus[1])
            numeric[0, joint_index] = (
                vmc_plus.length - vmc_minus.length
            ) / (2.0 * eps)
            angle_change = vmc_plus.phi - vmc_minus.phi
            angle_change = (angle_change + math.pi) % (2.0 * math.pi) - math.pi
            numeric[1, joint_index] = angle_change / (2.0 * eps)

        error = numeric - vmc.J_mat
        abs_error = float(np.max(np.abs(error)))
        relative_error = abs_error / max(1e-9, float(np.max(np.abs(numeric))))
        max_abs_error = max(max_abs_error, abs_error)
        max_relative_error = max(max_relative_error, relative_error)

        rows.append({
            "sample": index,
            "phi1": phi1,
            "phi4": phi4,
            "length": vmc.length,
            "phi": vmc.phi,
            "max_abs_error": abs_error,
            "relative_error": relative_error,
        })

    output = LOG_DIR / "vmc_jacobian.csv"
    write_csv(output, rows)
    print("VMC Jacobian log:", output)
    print("  max_abs_error =", max_abs_error)
    print("  max_relative_error =", max_relative_error)


def k_fit_test(leg_length):
    config = RobotConfig()
    A, B, Ad, Bd, K_exact = calculate_exact_lqr(leg_length, config.dt)
    K_poly, clipped_length = calculate_polynomial_k(leg_length)

    exact_closed_loop = Ad - Bd @ K_exact
    poly_closed_loop = Ad - Bd @ K_poly

    print("K fit test:")
    print("  requested leg_length =", leg_length)
    print("  polynomial clipped_length =", clipped_length)
    print("  K_exact =")
    print(K_exact)
    print("  K_polynomial =")
    print(K_poly)
    print("  K_polynomial - K_exact =")
    print(K_poly - K_exact)
    print("  max abs error =", np.max(np.abs(K_poly - K_exact)))
    print("  exact max |eig| =", np.max(np.abs(np.linalg.eigvals(exact_closed_loop))))
    print("  poly max |eig| =", np.max(np.abs(np.linalg.eigvals(poly_closed_loop))))


def imu_test():
    model, data = open_model()
    imu_reader = MujocoImuReader()

    reset_nominal_pose(model, data, canonical_pitch=0.01, canonical_pitch_rate=0.0)
    imu = imu_reader.read_feedback(data)
    print("IMU pitch pose test:")
    print("  set theta_b = +0.01 rad, dtheta_b = 0")
    print("  imu.pitch =", imu.pitch)
    print("  imu.gyro_pitch =", imu.gyro_pitch)
    print("  raw orientation quaternion =", data.sensor("orientation").data.copy())

    reset_nominal_pose(model, data, canonical_pitch=0.0, canonical_pitch_rate=0.1)
    imu = imu_reader.read_feedback(data)
    print("IMU gyro test:")
    print("  set theta_b = 0, dtheta_b = +0.1 rad/s by freejoint qvel[4]")
    print("  imu.pitch =", imu.pitch)
    print("  imu.gyro_pitch =", imu.gyro_pitch)
    print("  raw gyro =", data.sensor("angular_vel").data.copy())


def theoretical_b_pulse_test():
    config = RobotConfig()
    model, data = open_model()
    motors = MujocoMotorInterface()
    motors.bind_model(model)
    imu_reader = MujocoImuReader()

    reset_nominal_pose(model, data)
    state0, feedback, imu, left_vmc, right_vmc = read_full_state(
        model,
        data,
        motors,
        imu_reader,
    )
    leg_length = state0["average_leg_length"]
    A, B, Ad, Bd, K = calculate_exact_lqr(leg_length, config.dt)
    theoretical = B[[1, 3, 5], :]

    snapshot_qpos = data.qpos.copy()
    snapshot_qvel = data.qvel.copy()
    snapshot_ctrl = data.ctrl.copy()

    def measure_response(tau_w_total, tau_l_total):
        data.qpos[:] = snapshot_qpos
        data.qvel[:] = snapshot_qvel
        data.ctrl[:] = snapshot_ctrl
        mujoco.mj_forward(model, data)

        before, feedback, imu, left_vmc, right_vmc = read_full_state(
            model,
            data,
            motors,
            imu_reader,
        )
        command = compose_common_command(
            left_vmc,
            right_vmc,
            tau_w_total,
            tau_l_total,
            0.0,
            0.0,
        )
        motors.write_torque(data, command)
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        after, feedback, imu, left_vmc, right_vmc = read_full_state(
            model,
            data,
            motors,
            imu_reader,
            previous=before,
        )
        return np.array([
            (after["dx"] - before["dx"]) / config.dt,
            (after["dtheta_l"] - before["dtheta_l"]) / config.dt,
            (after["dtheta_b"] - before["dtheta_b"]) / config.dt,
        ])

    baseline = measure_response(0.0, 0.0)
    wheel = measure_response(0.1, 0.0) - baseline
    hip = measure_response(0.0, 0.1) - baseline

    rows = [
        {
            "input": "tau_w_total +0.1",
            "measured_ddx_per_input": wheel[0] / 0.1,
            "measured_ddtheta_l_per_input": wheel[1] / 0.1,
            "measured_ddtheta_b_per_input": wheel[2] / 0.1,
            "theory_ddx_per_input": theoretical[0, 0],
            "theory_ddtheta_l_per_input": theoretical[1, 0],
            "theory_ddtheta_b_per_input": theoretical[2, 0],
        },
        {
            "input": "tau_l_total +0.1",
            "measured_ddx_per_input": hip[0] / 0.1,
            "measured_ddtheta_l_per_input": hip[1] / 0.1,
            "measured_ddtheta_b_per_input": hip[2] / 0.1,
            "theory_ddx_per_input": theoretical[0, 1],
            "theory_ddtheta_l_per_input": theoretical[1, 1],
            "theory_ddtheta_b_per_input": theoretical[2, 1],
        },
    ]

    output = LOG_DIR / "b_pulse.csv"
    write_csv(output, rows)
    print("B pulse log:", output)
    print("leg_length =", leg_length)
    for row in rows:
        print(row)


def fixed_balance_test(steps, canonical_pitch):
    config = RobotConfig()
    model, data = open_model()
    motors = MujocoMotorInterface()
    motors.bind_model(model)
    imu_reader = MujocoImuReader()

    reset_nominal_pose(model, data, canonical_pitch=canonical_pitch)
    first_state, feedback, imu, left_vmc, right_vmc = read_full_state(
        model,
        data,
        motors,
        imu_reader,
    )

    leg_length = first_state["average_leg_length"]
    A, B, Ad, Bd, K = calculate_exact_lqr(leg_length, config.dt)
    reference = np.array([first_state["x"], 0.0, 0.0, 0.0, 0.0, 0.0])

    total_mass = (
        config.body_mass
        + 2.0 * config.wheel_mass
        + config.total_leg_mass
    )
    support_force = total_mass * config.gravity / 2.0

    rows = []
    previous = None
    for step in range(steps):
        state, feedback, imu, left_vmc, right_vmc = read_full_state(
            model,
            data,
            motors,
            imu_reader,
            previous=previous,
        )
        observed = np.array([
            state["x"],
            state["dx"],
            state["theta_l"],
            state["dtheta_l"],
            state["theta_b"],
            state["dtheta_b"],
        ])
        tau = -K @ (observed - reference)
        tau_w_total = float(tau[0])
        tau_l_total = float(tau[1])

        raw_command = compose_common_command(
            left_vmc,
            right_vmc,
            tau_w_total,
            tau_l_total,
            support_force,
            support_force,
        )
        command, saturated = clamp_command(raw_command, config)
        motors.write_torque(data, command)

        row = dict(state)
        row.update({
            "step": step,
            "tau_w_total": tau_w_total,
            "tau_l_total": tau_l_total,
            "left_wheel_torque": command.left_wheel,
            "right_wheel_torque": command.right_wheel,
            "left_virtual_hip_torque": 0.5 * tau_l_total,
            "right_virtual_hip_torque": 0.5 * tau_l_total,
            "saturated": int(saturated),
            "K_source": "exact",
        })
        row.update(command_to_dict("motor_", command))
        rows.append(row)

        previous = state
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)

    output = LOG_DIR / "fixed_balance.csv"
    write_csv(output, rows)
    print("fixed balance log:", output)
    print("  steps =", steps)
    print("  initial average_leg_length =", leg_length)
    print("  exact K used at this length")


def odom_test(steps, wheel_total, hip_total):
    config = RobotConfig()
    model, data = open_model()
    motors = MujocoMotorInterface()
    motors.bind_model(model)
    imu_reader = MujocoImuReader()

    reset_nominal_pose(model, data)
    total_mass = (
        config.body_mass
        + 2.0 * config.wheel_mass
        + config.total_leg_mass
    )
    support_force = total_mass * config.gravity / 2.0
    rows = []
    previous = None
    for step in range(steps):
        try:
            state, feedback, imu, left_vmc, right_vmc = read_full_state(
                model,
                data,
                motors,
                imu_reader,
                previous=previous,
            )
        except ValueError as error:
            rows.append({
                "step": step,
                "time": float(data.time),
                "error": str(error),
            })
            break
        command = compose_common_command(
            left_vmc,
            right_vmc,
            wheel_total,
            hip_total,
            support_force,
            support_force,
        )
        motors.write_torque(data, command)

        row = dict(state)
        row.update({
            "step": step,
            "tau_w_total": wheel_total,
            "tau_l_total": hip_total,
            "error": "",
        })
        rows.append(row)
        previous = state
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)

    output = LOG_DIR / "odom.csv"
    write_csv(output, rows)
    print("odom log:", output)


def all_static():
    check_dt()
    print("")
    print_actuator_info()
    print("")
    imu_test()
    print("")
    vmc_jacobian_test(100)
    print("")
    k_fit_test(RobotConfig().stand_leg_length)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=[
        "all_static",
        "dt",
        "actuators",
        "actuator_pulse",
        "imu",
        "vmc_jacobian",
        "k_fit",
        "pulse_b",
        "fixed_balance",
        "odom",
    ])
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--leg-length", type=float, default=RobotConfig().stand_leg_length)
    parser.add_argument("--pitch", type=float, default=0.01)
    parser.add_argument("--wheel-total", type=float, default=0.0)
    parser.add_argument("--hip-total", type=float, default=0.0)
    args = parser.parse_args()

    if args.mode == "all_static":
        all_static()
    elif args.mode == "dt":
        check_dt()
    elif args.mode == "actuators":
        print_actuator_info()
    elif args.mode == "actuator_pulse":
        actuator_pulse_test()
    elif args.mode == "imu":
        imu_test()
    elif args.mode == "vmc_jacobian":
        vmc_jacobian_test(args.samples)
    elif args.mode == "k_fit":
        k_fit_test(args.leg_length)
    elif args.mode == "pulse_b":
        theoretical_b_pulse_test()
    elif args.mode == "fixed_balance":
        fixed_balance_test(args.steps, args.pitch)
    elif args.mode == "odom":
        odom_test(args.steps, args.wheel_total, args.hip_total)


if __name__ == "__main__":
    main()

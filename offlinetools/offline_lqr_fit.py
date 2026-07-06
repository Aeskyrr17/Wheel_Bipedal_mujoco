"""不同腿长下离线计算 LQR，并将 K 的每个元素拟合为三次多项式。"""

import os

import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.signal import cont2discrete

from dynamic_jacobian import calculate_ab, load_fixed_parameters


MAX_LEN = 0.17
MIN_LEN = 0.09
LEN_STEP = 0.005
DT = 0.002

# 状态：x, dx, theta_l, dtheta_l, theta_b, dtheta_b
Q = np.diag([5000, 200, 150, 100, 9000, 500])

# 输入：tau_w, tau_l
R = np.diag([2.0, 1.0])


def calculate_leg_parameters(leg_length, fixed_parameters):
    """
    当前先采用 cal_lqr_k.m 的 L=l_w+l_b 约束和细杆近似。
    如果后续打表就替换这个函数
        leg_com_from_wheel = l_w
        leg_com_from_body  = l_b
        leg_inertia        = I_l
    """
    leg_mass = fixed_parameters["leg_mass"]

    leg_parameters = {
        "leg_com_from_wheel": leg_length / 2.0,
        "leg_com_from_body": leg_length / 2.0,
        "leg_inertia": leg_mass * leg_length**2 / 3.0,
    }

    return leg_parameters


def discretize_system(A, B, dt):
    state_count = A.shape[0]
    input_count = B.shape[1]
    C = np.eye(state_count)
    D = np.zeros((state_count, input_count))

    result = cont2discrete((A, B, C, D), dt, method="zoh")
    return result[0], result[1]


def calculate_lqr_gain(Ad, Bd, Q, R):
    P = solve_discrete_are(Ad, Bd, Q, R)
    left = R + Bd.T @ P @ Bd
    right = Bd.T @ P @ Ad
    return np.linalg.solve(left, right)


def evaluate_polynomial(coefficients, leg_length):
    input_count = coefficients.shape[0]
    state_count = coefficients.shape[1]
    K = np.zeros((input_count, state_count))

    for input_index in range(input_count):
        for state_index in range(state_count):
            K[input_index, state_index] = np.polyval(
                coefficients[input_index, state_index],
                leg_length,
            )

    return K


def check_controllability(Ad, Bd):
    blocks = []
    current = Bd.copy()

    for unused_index in range(Ad.shape[0]):
        blocks.append(current)
        current = Ad @ current

    matrix = np.hstack(blocks)
    return np.linalg.matrix_rank(matrix)


def main():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    parameter_file = os.path.join(project_root, "config", "robot_params.npz")
    output_file = os.path.join(project_root, "config", "lqr_poly_coefficients.npz")

    fixed_parameters = load_fixed_parameters(parameter_file)
    fixed_parameters["gravity"] = 9.81

    leg_lengths = np.arange(
        MIN_LEN,
        MAX_LEN + LEN_STEP / 2.0,
        LEN_STEP,
    )

    K_samples = np.zeros((len(leg_lengths), 2, 6))
    Ad_samples = []
    Bd_samples = []

    for sample_index in range(len(leg_lengths)):
        leg_length = leg_lengths[sample_index]
        leg_parameters = calculate_leg_parameters(
            leg_length,
            fixed_parameters,
        )

        A, B = calculate_ab(fixed_parameters, leg_parameters)
        Ad, Bd = discretize_system(A, B, DT)

        controllability_rank = check_controllability(Ad, Bd)
        if controllability_rank < 6:
            raise ValueError(
                "腿长 %.4f m 时系统不可控，秩为 %d"
                % (leg_length, controllability_rank)
            )

        K = calculate_lqr_gain(Ad, Bd, Q, R)
        K_samples[sample_index] = K
        Ad_samples.append(Ad)
        Bd_samples.append(Bd)

        print("L=%.4f m, controllability rank=%d" % (
            leg_length,
            controllability_rank,
        ))

    polynomial_order = 3
    coefficients = np.zeros((2, 6, polynomial_order + 1))

    for input_index in range(2):
        for state_index in range(6):
            coefficients[input_index, state_index] = np.polyfit(
                leg_lengths,
                K_samples[:, input_index, state_index],
                polynomial_order,
            )

    maximum_gain_error = 0.0
    maximum_eigenvalue = 0.0

    for sample_index in range(len(leg_lengths)):
        fitted_K = evaluate_polynomial(
            coefficients,
            leg_lengths[sample_index],
        )
        exact_K = K_samples[sample_index]
        error = np.max(np.abs(fitted_K - exact_K))
        maximum_gain_error = max(maximum_gain_error, error)

        closed_loop = (
            Ad_samples[sample_index]
            - Bd_samples[sample_index] @ fitted_K
        )
        eigenvalue = np.max(np.abs(np.linalg.eigvals(closed_loop)))
        maximum_eigenvalue = max(maximum_eigenvalue, eigenvalue)

        if eigenvalue >= 1.0:
            raise ValueError(
                "拟合 K 在腿长 %.4f m 处不稳定，最大特征值模 %.8f"
                % (leg_lengths[sample_index], eigenvalue)
            )

    np.savez(
        output_file,
        coefficients=coefficients,
        leg_lengths=leg_lengths,
        K_samples=K_samples,
        Q=Q,
        R=R,
        dt=DT,
    )

    print("\n已保存：" + output_file)
    print("系数尺寸：", coefficients.shape)
    print("最大 K 拟合误差：", maximum_gain_error)
    print("最大闭环特征值模：", maximum_eigenvalue)


if __name__ == "__main__":
    main()


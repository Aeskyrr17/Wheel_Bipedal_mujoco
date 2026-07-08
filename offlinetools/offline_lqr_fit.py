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
Q = np.diag([3000, 500, 6000, 2000, 6000, 500])

# 输入：tau_w, tau_l
R = np.diag([3.0, 1.0])


def calculate_leg_parameters(leg_length, fixed_parameters):
    """
    当前先采用 cal_lqr_k.m 的 L=l_w+l_b 约束和细杆近似。
    fixed_parameters["leg_mass"] 是左右两套腿的总质量，即整车共模等效量。

    如果后续打表就替换这个函数：
        leg_com_from_wheel = l_w
        leg_com_from_body  = l_b
        leg_inertia        = I_l，必须绕腿部等效刚体自身质心计算
    """
    leg_mass = fixed_parameters["leg_mass"]

    leg_parameters = {
        "leg_com_from_wheel": leg_length / 2.0,
        "leg_com_from_body": leg_length / 2.0,
        # 临时等效近似：左右腿总质量合成一根均匀细杆，并绕自身质心取惯量。
        # 更准确的方法应由当前五连杆构型计算各连杆质心、自身惯量，
        # 再用平行轴定理得到整车共模腿部等效质心惯量。
        "leg_inertia": leg_mass * leg_length**2 / 12.0,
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


def format_float(value):
    return "%.9g" % float(value)


def build_parameter_report(
    fixed_parameters,
    leg_lengths,
    controllability_ranks,
    fit_errors,
    exact_closed_loop_max_eigenvalues,
    fitted_closed_loop_max_eigenvalues,
):
    min_length = float(np.min(leg_lengths))
    max_length = float(np.max(leg_lengths))
    old_leg_mass = fixed_parameters["legacy_leg_mass"]
    new_leg_mass = fixed_parameters["leg_mass"]

    old_leg_inertia_min = old_leg_mass * min_length**2 / 3.0
    old_leg_inertia_max = old_leg_mass * max_length**2 / 3.0
    new_leg_inertia_min = new_leg_mass * min_length**2 / 12.0
    new_leg_inertia_max = new_leg_mass * max_length**2 / 12.0

    lines = []
    lines.append("LQR 整车共模参数与检查报告")
    lines.append("=" * 42)
    lines.append("")
    lines.append("模型定义：")
    lines.append("  状态 = [x, dx, theta_l, dtheta_l, theta_b, dtheta_b]")
    lines.append("  输入 = [tau_w_total, tau_l_total]")
    lines.append("  tau_w_total 是左右轮力矩之和；tau_l_total 是左右虚拟髋力矩之和。")
    lines.append("  实时控制器在对称共模下再把 total 平均分给左右两侧。")
    lines.append("")
    lines.append("修改前/修改后参数对比：")
    lines.append("  wheel_mass:")
    lines.append("    修改前 = " + format_float(fixed_parameters["single_wheel_mass"]) + " kg，单个轮子")
    lines.append("    修改后 = " + format_float(fixed_parameters["wheel_mass"]) + " kg，左右两个轮子总和")
    lines.append("  leg_mass:")
    lines.append("    修改前 = " + format_float(old_leg_mass) + " kg，单侧腿/原 total_leg_mass 的一半")
    lines.append("    修改后 = " + format_float(new_leg_mass) + " kg，左右两套腿总质量")
    lines.append("  body_mass:")
    lines.append("    修改前 = " + format_float(fixed_parameters["body_mass"]) + " kg，完整机身量")
    lines.append("    修改后 = " + format_float(fixed_parameters["body_mass"]) + " kg，完整机身刚性总成，仍只计算一次")
    lines.append("  wheel_inertia:")
    lines.append("    修改前 = " + format_float(fixed_parameters["single_wheel_inertia"]) + " kg*m^2，单轮绕滚动轴")
    lines.append("    修改后 = " + format_float(fixed_parameters["wheel_inertia"]) + " kg*m^2，左右双轮绕滚动轴总和")
    lines.append("  leg_inertia:")
    lines.append("    修改前 = 1/3 * m_side * L^2，绕端点；L=["
                 + format_float(min_length) + ", " + format_float(max_length)
                 + "] 时为 [" + format_float(old_leg_inertia_min) + ", "
                 + format_float(old_leg_inertia_max) + "] kg*m^2")
    lines.append("    修改后 = 1/12 * m_total * L^2，绕腿等效质心；L=["
                 + format_float(min_length) + ", " + format_float(max_length)
                 + "] 时为 [" + format_float(new_leg_inertia_min) + ", "
                 + format_float(new_leg_inertia_max) + "] kg*m^2")
    lines.append("  body_inertia:")
    lines.append("    修改前 = " + format_float(fixed_parameters["legacy_body_inertia"]) + " kg*m^2，torso body 局部 Iyy")
    lines.append("    修改后 = " + format_float(fixed_parameters["body_inertia"]) + " kg*m^2，完整机身刚性总成绕组合质心 Pitch 轴")
    lines.append("  body_com_offset:")
    lines.append("    修改前 = " + format_float(fixed_parameters["legacy_body_com_offset"]) + " m，abs(imu site z)，不是质心距离")
    lines.append("    修改后 = " + format_float(fixed_parameters["body_com_offset"]) + " m，髋关节中点到机身组合质心沿机身 z 轴的有符号距离")
    lines.append("")
    lines.append("A/B/K 检查：")
    lines.append("  腿长采样点数 = " + str(len(leg_lengths)))
    lines.append("  可控性秩 min/max = "
                 + str(int(np.min(controllability_ranks))) + "/"
                 + str(int(np.max(controllability_ranks))))
    lines.append("  精确 K 与三次拟合 K 最大元素误差 = "
                 + format_float(np.max(fit_errors)))
    lines.append("  精确 K 闭环 max |eig(Ad-BdK)| = "
                 + format_float(np.max(exact_closed_loop_max_eigenvalues)))
    lines.append("  拟合 K 闭环 max |eig(Ad-BdKfit)| = "
                 + format_float(np.max(fitted_closed_loop_max_eigenvalues)))
    lines.append("")
    lines.append("逐腿长检查：")
    for index in range(len(leg_lengths)):
        lines.append(
            "  L="
            + format_float(leg_lengths[index])
            + " rank="
            + str(int(controllability_ranks[index]))
            + " fit_error="
            + format_float(fit_errors[index])
            + " exact_cl="
            + format_float(exact_closed_loop_max_eigenvalues[index])
            + " fitted_cl="
            + format_float(fitted_closed_loop_max_eigenvalues[index])
        )
    lines.append("")

    return "\n".join(lines)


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
    A_samples = []
    B_samples = []
    Ad_samples = []
    Bd_samples = []
    controllability_ranks = np.zeros(len(leg_lengths), dtype=int)

    for sample_index in range(len(leg_lengths)):
        leg_length = leg_lengths[sample_index]
        leg_parameters = calculate_leg_parameters(
            leg_length,
            fixed_parameters,
        )

        A, B = calculate_ab(fixed_parameters, leg_parameters)
        Ad, Bd = discretize_system(A, B, DT)

        controllability_rank = check_controllability(Ad, Bd)
        controllability_ranks[sample_index] = controllability_rank
        if controllability_rank < 6:
            raise ValueError(
                "腿长 %.4f m 时系统不可控，秩为 %d"
                % (leg_length, controllability_rank)
            )

        K = calculate_lqr_gain(Ad, Bd, Q, R)
        K_samples[sample_index] = K
        A_samples.append(A)
        B_samples.append(B)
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

    fit_errors = np.zeros(len(leg_lengths))
    exact_closed_loop_max_eigenvalues = np.zeros(len(leg_lengths))
    fitted_closed_loop_max_eigenvalues = np.zeros(len(leg_lengths))

    for sample_index in range(len(leg_lengths)):
        fitted_K = evaluate_polynomial(
            coefficients,
            leg_lengths[sample_index],
        )
        exact_K = K_samples[sample_index]
        error = np.max(np.abs(fitted_K - exact_K))
        fit_errors[sample_index] = error

        exact_closed_loop = (
            Ad_samples[sample_index]
            - Bd_samples[sample_index] @ exact_K
        )
        exact_eigenvalue = np.max(np.abs(np.linalg.eigvals(exact_closed_loop)))
        exact_closed_loop_max_eigenvalues[sample_index] = exact_eigenvalue
        if exact_eigenvalue >= 1.0:
            raise ValueError(
                "精确 K 在腿长 %.4f m 处不稳定，最大特征值模 %.8f"
                % (leg_lengths[sample_index], exact_eigenvalue)
            )

        fitted_closed_loop = (
            Ad_samples[sample_index]
            - Bd_samples[sample_index] @ fitted_K
        )
        eigenvalue = np.max(np.abs(np.linalg.eigvals(fitted_closed_loop)))
        fitted_closed_loop_max_eigenvalues[sample_index] = eigenvalue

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
        A_samples=np.asarray(A_samples),
        B_samples=np.asarray(B_samples),
        Ad_samples=np.asarray(Ad_samples),
        Bd_samples=np.asarray(Bd_samples),
        controllability_ranks=controllability_ranks,
        fit_errors=fit_errors,
        exact_closed_loop_max_eigenvalues=exact_closed_loop_max_eigenvalues,
        fitted_closed_loop_max_eigenvalues=fitted_closed_loop_max_eigenvalues,
        Q=Q,
        R=R,
        dt=DT,
    )

    report = build_parameter_report(
        fixed_parameters,
        leg_lengths,
        controllability_ranks,
        fit_errors,
        exact_closed_loop_max_eigenvalues,
        fitted_closed_loop_max_eigenvalues,
    )
    report_file = os.path.join(project_root, "config", "lqr_parameter_report.txt")
    with open(report_file, "w", encoding="utf-8") as file:
        file.write(report)

    print("\n已保存：" + output_file)
    print("已保存：" + report_file)
    print("系数尺寸：", coefficients.shape)
    print("最大 K 拟合误差：", np.max(fit_errors))
    print("精确 K 最大闭环特征值模：", np.max(exact_closed_loop_max_eigenvalues))
    print("拟合 K 最大闭环特征值模：", np.max(fitted_closed_loop_max_eigenvalues))


if __name__ == "__main__":
    main()

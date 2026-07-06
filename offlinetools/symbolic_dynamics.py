"""严格对应 cal_lqr_k.m 的符号动力学和线性化。

状态顺序：x, dx, theta_l, dtheta_l, theta_b, dtheta_b
输入顺序：tau_w, tau_l

这里使用隐式函数线性化八个牛顿－欧拉方程。它与 MATLAB 中先用
linsolve 解出加速度、再对状态方程求 jacobian 的结果等价，但不会
生成很大的中间加速度表达式。
"""

import sympy as sp


def build_symbolic_ab():
    # 物理参数。顺序也是数值函数的参数顺序。
    g, m_w, m_l, m_b = sp.symbols("g m_w m_l m_b", real=True)
    R, l_w, l_b, d = sp.symbols("R l_w l_b d", real=True)
    I_w, I_l, I_b = sp.symbols("I_w I_l I_b", real=True)

    parameter_symbols = [
        g,
        m_w,
        m_l,
        m_b,
        R,
        l_w,
        l_b,
        d,
        I_w,
        I_l,
        I_b,
    ]

    # 状态和输入。
    x, dx = sp.symbols("x dx", real=True)
    theta_l, dtheta_l = sp.symbols("theta_l dtheta_l", real=True)
    theta_b, dtheta_b = sp.symbols("theta_b dtheta_b", real=True)
    tau_w, tau_l = sp.symbols("tau_w tau_l", real=True)

    state = sp.Matrix([x, dx, theta_l, dtheta_l, theta_b, dtheta_b])
    control = sp.Matrix([tau_w, tau_l])

    # MATLAB unknowns 中的八个未知量。
    ddx, ddtheta_l, ddtheta_b = sp.symbols(
        "ddx ddtheta_l ddtheta_b", real=True
    )
    friction = sp.symbols("f", real=True)
    F_w_h, F_w_v, F_l_h, F_l_v = sp.symbols(
        "F_w_h F_w_v F_l_h F_l_v", real=True
    )

    unknowns = sp.Matrix([
        ddx,
        ddtheta_l,
        ddtheta_b,
        friction,
        F_w_h,
        F_w_v,
        F_l_h,
        F_l_v,
    ])

    # 与 cal_lqr_k.m 完全相同：L 是轮心到髋关节的距离。
    L = l_w + l_b

    # 机身质心加速度。
    a_b_x = (
        ddx
        + L * sp.cos(theta_l) * ddtheta_l
        - L * sp.sin(theta_l) * dtheta_l**2
        + d * sp.cos(theta_b) * ddtheta_b
        - d * sp.sin(theta_b) * dtheta_b**2
    )
    a_b_y = (
        -L * sp.sin(theta_l) * ddtheta_l
        - L * sp.cos(theta_l) * dtheta_l**2
        - d * sp.sin(theta_b) * ddtheta_b
        - d * sp.cos(theta_b) * dtheta_b**2
    )

    # 腿部质心加速度。
    a_l_x = (
        ddx
        + l_w * sp.cos(theta_l) * ddtheta_l
        - l_w * sp.sin(theta_l) * dtheta_l**2
    )
    a_l_y = (
        -l_w * sp.sin(theta_l) * ddtheta_l
        - l_w * sp.cos(theta_l) * dtheta_l**2
    )

    # 每一项都是 MATLAB 等式 lhs-rhs，因此平衡时 residual=0。
    residual = sp.Matrix([
        F_l_h - m_b * a_b_x,
        F_l_v - m_b * g - m_b * a_b_y,
        I_b * ddtheta_b
        - (-tau_l - F_l_h * d * sp.cos(theta_b)
           + F_l_v * d * sp.sin(theta_b)),
        F_w_h - F_l_h - m_l * a_l_x,
        F_w_v - F_l_v - m_l * g - m_l * a_l_y,
        I_l * ddtheta_l
        - (tau_l - tau_w
           + (F_w_v * l_w + F_l_v * l_b) * sp.sin(theta_l)
           - (F_w_h * l_w + F_l_h * l_b) * sp.cos(theta_l)),
        friction - F_w_h - m_w * ddx,
        tau_w - friction * R - I_w * ddx / R,
    ])

    # 先在 X=0、u=0 求八个未知量的平衡值。内部支持力不能假设为零。
    zero_state_control = {
        x: 0,
        dx: 0,
        theta_l: 0,
        dtheta_l: 0,
        theta_b: 0,
        dtheta_b: 0,
        tau_w: 0,
        tau_l: 0,
    }

    equilibrium_equations = residual.subs(zero_state_control)
    equilibrium_matrix, equilibrium_rhs = sp.linear_eq_to_matrix(
        list(equilibrium_equations),
        list(unknowns),
    )
    equilibrium_unknowns = equilibrium_matrix.inv() * equilibrium_rhs

    equilibrium_point = dict(zero_state_control)
    for index in range(len(unknowns)):
        equilibrium_point[unknowns[index]] = equilibrium_unknowns[index]

    # 对 F(z,X,u)=0 做隐式求导：
    # dz/dX = -(dF/dz)^(-1) * dF/dX
    # dz/du = -(dF/dz)^(-1) * dF/du
    residual_unknown_jacobian = residual.jacobian(unknowns).subs(
        equilibrium_point
    )
    residual_state_jacobian = residual.jacobian(state).subs(
        equilibrium_point
    )
    residual_control_jacobian = residual.jacobian(control).subs(
        equilibrium_point
    )

    unknown_state_jacobian = -residual_unknown_jacobian.inv() * (
        residual_state_jacobian
    )
    unknown_control_jacobian = -residual_unknown_jacobian.inv() * (
        residual_control_jacobian
    )

    # unknowns 的前三项依次是 ddx、ddtheta_l、ddtheta_b。
    acceleration_state_jacobian = unknown_state_jacobian[:3, :]
    acceleration_control_jacobian = unknown_control_jacobian[:3, :]

    # 拼成 cal_lqr_k.m 中 f_X_u 的完整 Jacobian。
    A = sp.zeros(6, 6)
    A[0, 1] = 1
    A[2, 3] = 1
    A[4, 5] = 1
    A[1, :] = acceleration_state_jacobian[0, :]
    A[3, :] = acceleration_state_jacobian[1, :]
    A[5, :] = acceleration_state_jacobian[2, :]

    B = sp.zeros(6, 2)
    B[1, :] = acceleration_control_jacobian[0, :]
    B[3, :] = acceleration_control_jacobian[1, :]
    B[5, :] = acceleration_control_jacobian[2, :]

    return A, B, parameter_symbols

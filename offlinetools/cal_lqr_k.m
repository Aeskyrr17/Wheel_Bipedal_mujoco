clear;
clc;

%% 符号变量

% 物理常数
syms g real

% 质量
syms m_w m_l m_b real

% 长度
syms R l_w l_b d real

% 状态变量
% theta_l：腿与竖直方向的夹角
% theta_b：机身与水平方向的夹角
syms theta_l theta_b real
syms dtheta_l dtheta_b real
syms ddtheta_l ddtheta_b real

% 轮子转动变量，目前未直接参与后续计算
syms phi dphi real

% 惯量
syms I_w I_l I_b real

% 作用力
% F_w：轮子对腿的作用力
% F_l：腿对机身的作用力
syms F_w_h F_w_v F_l_h F_l_v real

% 地面对轮子的摩擦力
syms f real

% 轮心水平位置、速度、加速度
syms x dx ddx real

% 驱动力矩
syms tau_w tau_l real


%% 几何参数

% 轮心到髋关节的距离
L = l_w + l_b;


%% 机身动力学

% 髋关节位置：
%
% x_H = x + L*sin(theta_l)
% y_H =     L*cos(theta_l)
%
% 当前机身质心位置隐含为：
%
% x_b = x_H + d*sin(theta_b)
% y_b = y_H + d*cos(theta_b)
%
% 因此 d 表示髋关节到机身质心沿机身局部竖直方向的距离。
% 当 theta_b = 0 时，机身水平，质心位于髋关节正上方。

% 机身质心水平加速度
a_b_x = ddx ...
      + L*cos(theta_l)*ddtheta_l ...
      - L*sin(theta_l)*dtheta_l^2 ...
      + d*cos(theta_b)*ddtheta_b ...
      - d*sin(theta_b)*dtheta_b^2;

% 机身质心竖直加速度
a_b_y = -L*sin(theta_l)*ddtheta_l ...
        - L*cos(theta_l)*dtheta_l^2 ...
        - d*sin(theta_b)*ddtheta_b ...
        - d*cos(theta_b)*dtheta_b^2;

% 机身水平方向牛顿第二定律
eq_b_x = F_l_h == m_b*a_b_x;

% 机身竖直方向牛顿第二定律
eq_b_y = F_l_v - m_b*g == m_b*a_b_y;

% 机身绕质心的转动方程
eq_b_rot = I_b*ddtheta_b == ...
           -tau_l ...
           - F_l_h*d*cos(theta_b) ...
           + F_l_v*d*sin(theta_b);


%% 腿部动力学

% 腿质心位置：
%
% x_l = x + l_w*sin(theta_l)
% y_l =     l_w*cos(theta_l)

% 腿质心水平加速度
a_l_x = ddx ...
      + l_w*cos(theta_l)*ddtheta_l ...
      - l_w*sin(theta_l)*dtheta_l^2;

% 腿质心竖直加速度
a_l_y = -l_w*sin(theta_l)*ddtheta_l ...
        - l_w*cos(theta_l)*dtheta_l^2;

% 腿部水平方向牛顿第二定律
eq_l_x = F_w_h - F_l_h == m_l*a_l_x;

% 腿部竖直方向牛顿第二定律
eq_l_y = F_w_v - F_l_v - m_l*g == m_l*a_l_y;

% 腿部绕质心的转动方程
eq_l_rot = I_l*ddtheta_l == ...
           tau_l - tau_w ...
           + (F_w_v*l_w + F_l_v*l_b)*sin(theta_l) ...
           - (F_w_h*l_w + F_l_h*l_b)*cos(theta_l);


%% 轮子动力学

% 轮子水平方向牛顿第二定律
eq_w_x = f - F_w_h == m_w*ddx;

% 轮子转动方程
%
% 使用纯滚动约束：
% ddphi = ddx/R
eq_w_rot = tau_w - f*R == I_w*ddx/R;


%% 联立牛顿－欧拉方程

unknowns = [
    ddx;
    ddtheta_l;
    ddtheta_b;
    f;
    F_w_h;
    F_w_v;
    F_l_h;
    F_l_v
];

% 八个牛顿－欧拉方程
eqs_NE = [
    eq_b_x;
    eq_b_y;
    eq_b_rot;
    eq_l_x;
    eq_l_y;
    eq_l_rot;
    eq_w_x;
    eq_w_rot
];

% 转换为：
%
% A_NE * unknowns = b_NE
[A_NE, b_NE] = equationsToMatrix(eqs_NE, unknowns);

% 联立求解
sol_NE = linsolve(A_NE, b_NE);

% 只化简需要的三个广义加速度
ddx_expr = simplify(sol_NE(1), 'Steps', 50);

ddtheta_l_expr = simplify(sol_NE(2), 'Steps', 50);

ddtheta_b_expr = simplify(sol_NE(3), 'Steps', 50);


%% 中间作用力，可按需启用

% f_expr     = simplify(sol_NE(4), 'Steps', 30);
% F_w_h_expr = simplify(sol_NE(5), 'Steps', 30);
% F_w_v_expr = simplify(sol_NE(6), 'Steps', 30);
% F_l_h_expr = simplify(sol_NE(7), 'Steps', 30);
% F_l_v_expr = simplify(sol_NE(8), 'Steps', 30);


%% 检查牛顿－欧拉方程求解结果

% residual = lhs(eqs_NE) - rhs(eqs_NE);
%
% check_result = simplify( ...
%     subs(residual, unknowns, sol_NE), ...
%     'Steps', 50);
%
% disp('Newton-Euler residual =');
% disp(check_result);


%% 非线性状态空间模型

% 状态顺序：
%
% X(1) = x
% X(2) = dx
% X(3) = theta_l
% X(4) = dtheta_l
% X(5) = theta_b
% X(6) = dtheta_b

X = [
    x;
    dx;
    theta_l;
    dtheta_l;
    theta_b;
    dtheta_b
];

% 输入：
%
% u(1) = tau_w
% u(2) = tau_l
u = [
    tau_w;
    tau_l
];

% 非线性状态方程：
%
% dX/dt = f(X,u)
f_X_u = [
    dx;
    ddx_expr;
    dtheta_l;
    ddtheta_l_expr;
    dtheta_b;
    ddtheta_b_expr
];

% 非线性模型的 Jacobian
A = jacobian(f_X_u, X);
B = jacobian(f_X_u, u);


%% 平衡点

% 平衡状态：
%
% x            = 0
% dx           = 0
% theta_l      = 0，腿竖直
% dtheta_l     = 0
% theta_b      = 0，机身水平
% dtheta_b     = 0

% 注意：排列顺序必须严格对应 X
X_eq = [
    0;      % x
    0;      % dx
    0;      % theta_l
    0;      % dtheta_l
    0;      % theta_b
    0       % dtheta_b
];

u_eq = [
    0;      % tau_w
    0       % tau_l
];


%% 验证选取的点是否为平衡点

% eq_check = simplify( ...
%     subs(f_X_u, [X; u], [X_eq; u_eq]), ...
%     'Steps', 50);
%
% disp('Equilibrium check =');
% disp(eq_check);


%% 在平衡点处线性化

A = subs(A, [X; u], [X_eq; u_eq]);
B = subs(B, [X; u], [X_eq; u_eq]);

A = simplify(A, 'Steps', 50);
B = simplify(B, 'Steps', 50);


%% 输出线性化结果

disp('A matrix =');
disp(A);

disp('B matrix =');
disp(B);
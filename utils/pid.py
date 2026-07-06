"""通用离散 PID 控制器。

基本用法：

    pid = PID(kp=1.0, ki=0.1, kd=0.01, dt=0.002, output_limit=10.0)
    output = pid.update(measurement=current_value, target=target_value)
"""


class PID:
    def __init__(
        self,
        kp,
        ki,
        kd,
        dt,
        output_limit=None,
        integral_limit=None,
        feedforward=0.0,
        derivative_filter=0.0,
        derivative_on_measurement=True,
    ):
        if dt <= 0.0:
            raise ValueError("dt 必须大于 0")
        if derivative_filter < 0.0 or derivative_filter >= 1.0:
            raise ValueError("derivative_filter 必须在 [0, 1) 范围内")

        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.dt = float(dt)

        self.output_min, self.output_max = self._make_limits(
            output_limit,
            zero_means_unlimited=False,
        )
        self.integral_min, self.integral_max = self._make_limits(
            integral_limit,
            zero_means_unlimited=True,
        )

        self.feedforward = float(feedforward)
        self.derivative_filter = float(derivative_filter)
        self.derivative_on_measurement = derivative_on_measurement

        self.integral = 0.0
        self.previous_error = None
        self.previous_measurement = None
        self.derivative = 0.0

        # 保存各分量，方便调试和画图。
        self.p_term = 0.0
        self.i_term = 0.0
        self.d_term = 0.0
        self.ff_term = 0.0
        self.output = 0.0

    def update(self, measurement, target=0.0, dt=None, feedforward=None):
        """根据当前测量值和目标值计算一次 PID 输出。"""
        if dt is None:
            dt = self.dt
        if dt <= 0.0:
            raise ValueError("dt 必须大于 0")

        measurement = float(measurement)
        target = float(target)
        error = target - measurement

        # 默认对测量值微分，可避免目标突变造成微分冲击。
        raw_derivative = 0.0
        if self.derivative_on_measurement:
            if self.previous_measurement is not None:
                raw_derivative = -(
                    measurement - self.previous_measurement
                ) / dt
        elif self.previous_error is not None:
            raw_derivative = (error - self.previous_error) / dt

        alpha = self.derivative_filter
        self.derivative = (
            alpha * self.derivative
            + (1.0 - alpha) * raw_derivative
        )

        # 先计算候选积分，再通过条件积分实现抗饱和。
        candidate_integral = self.integral + error * dt
        candidate_integral = self._clip(
            candidate_integral,
            self.integral_min,
            self.integral_max,
        )

        if feedforward is None:
            feedforward = self.feedforward

        proportional = self.kp * error
        derivative = self.kd * self.derivative
        feedforward_term = float(feedforward)

        candidate_output = (
            proportional
            + self.ki * candidate_integral
            + derivative
            + feedforward_term
        )

        limited_output = self._clip(
            candidate_output,
            self.output_min,
            self.output_max,
        )

        # 若已经饱和且当前误差会使饱和更严重，则停止积分。
        drives_further_high = (
            candidate_output > limited_output and error > 0.0
        )
        drives_further_low = (
            candidate_output < limited_output and error < 0.0
        )

        if not drives_further_high and not drives_further_low:
            self.integral = candidate_integral

        self.p_term = proportional
        self.i_term = self.ki * self.integral
        self.d_term = derivative
        self.ff_term = feedforward_term

        unrestricted_output = (
            self.p_term
            + self.i_term
            + self.d_term
            + self.ff_term
        )
        self.output = self._clip(
            unrestricted_output,
            self.output_min,
            self.output_max,
        )

        self.previous_error = error
        self.previous_measurement = measurement

        return self.output

    def reset(self, integral=0.0, output=0.0):
        """清除控制器历史状态，适合模式切换或重新使能时调用。"""
        self.integral = self._clip(
            float(integral),
            self.integral_min,
            self.integral_max,
        )
        self.previous_error = None
        self.previous_measurement = None
        self.derivative = 0.0

        self.p_term = 0.0
        self.i_term = self.ki * self.integral
        self.d_term = 0.0
        self.ff_term = 0.0
        self.output = self._clip(
            float(output),
            self.output_min,
            self.output_max,
        )

    def set_gains(self, kp=None, ki=None, kd=None):
        """运行过程中按需修改 PID 参数。"""
        if kp is not None:
            self.kp = float(kp)
        if ki is not None:
            self.ki = float(ki)
        if kd is not None:
            self.kd = float(kd)

    @staticmethod
    def _make_limits(value, zero_means_unlimited):
        if value is None:
            return None, None

        if isinstance(value, (tuple, list)):
            if len(value) != 2:
                raise ValueError("限幅元组必须是 (最小值, 最大值)")
            lower = float(value[0])
            upper = float(value[1])
            if lower > upper:
                raise ValueError("限幅最小值不能大于最大值")
            return lower, upper

        limit = abs(float(value))
        if zero_means_unlimited and limit == 0.0:
            return None, None
        return -limit, limit

    @staticmethod
    def _clip(value, lower, upper):
        if lower is not None and value < lower:
            return lower
        if upper is not None and value > upper:
            return upper
        return value


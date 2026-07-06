"""轮式里程计。

当前只使用轮子编码器；以后加入 IMU 卡尔曼融合时，可以保持 update()
接口不变，只替换这个类内部的估计算法。
"""


class Odometry:
    def __init__(self, wheel_radius):
        self.wheel_radius = wheel_radius
        self.x = 0.0
        self.dx = 0.0

    def update(self, wheel_position, wheel_speed):
        self.x = wheel_position * self.wheel_radius
        self.dx = wheel_speed * self.wheel_radius

        return self.x, self.dx

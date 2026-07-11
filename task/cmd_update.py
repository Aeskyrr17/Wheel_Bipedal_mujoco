from dataclasses import dataclass
from dataclasses import field
import math

from utils.slope import Slope

@dataclass
class ChassisCmd:
    #发送给controller。
    x_ref: float = 0.0              # cmd.x
    v_ref: float = 0.0              # cmd.v
    yaw_ref: float = 0.0            # cmd.yaw
    dyaw_ref: float = 0.0           # cmd.dyaw
    dyaw_ref_slope: Slope = field(
        default_factory=lambda: Slope(default_val=0.0, path=0.1)
    )
    roll_ref: float = 0.0           # cmd.roll
    leg_length_ref: float = 0.0     # cmd.len
    leg_length_rate_ref: float = 0.0  # cmd.dlen

    move_enabled: bool = True
    paused: bool = False
    spin: bool = False
    jump: bool = False
    ground_detection_enabled: bool = False


class CmdUpdater:
    """把输入层 raw_cmd 整理成底盘控制使用的 chassis_cmd。"""

    def __init__(self, config):
        self.config = config
        self.chassis_cmd = ChassisCmd(leg_length_ref=config.stand_leg_length)

        self.x_maintain = 0.0
        self.maintained_x = False
        self.yaw_maintain = 0.0
        self.maintained_yaw = False

    def update(self, raw_cmd, odometry):
        cmd = self.chassis_cmd

        cmd.v_ref = raw_cmd.velocity
        cmd.yaw_ref = float(odometry.yaw)
        cmd.dyaw_ref = raw_cmd.dyaw
        cmd.roll_ref = 0.0
        cmd.leg_length_ref = raw_cmd.leg_length
        cmd.leg_length_rate_ref = 0.0
        cmd.move_enabled = not raw_cmd.paused
        cmd.paused = raw_cmd.paused
        cmd.spin = raw_cmd.spin
        cmd.jump = raw_cmd.jump
        cmd.ground_detection_enabled = raw_cmd.ground_detection_enabled

        if cmd.paused:
            cmd.v_ref = 0.0
            cmd.x_ref = float(odometry.x)
            cmd.yaw_ref = float(odometry.yaw)
            cmd.dyaw_ref_slope.set_default(0.0)
            self.maintained_x = False
            self.maintained_yaw = False
            return cmd
            

#处理小陀螺的指令
        if raw_cmd.spin:
            cmd.spin = True
            cmd.v_ref = 0.0
            cmd.dyaw_ref = cmd.dyaw_ref_slope.update_val(5.0 * math.pi)
            cmd.yaw_ref = float(odometry.yaw)
            cmd.roll_ref = 0.0
        else:
            cmd.dyaw_ref = cmd.dyaw_ref_slope.update_val(0.0)
#处理x是否maintain
        if abs(cmd.v_ref) < 0.005 and abs(cmd.v_ref - odometry.dx) < 0.3:
            if not self.maintained_x:
                self.x_maintain = float(odometry.x)
                self.maintained_x = True
            cmd.x_ref = self.x_maintain
        else:
            self.maintained_x = False
            cmd.x_ref = float(odometry.x) + cmd.v_ref * self.config.dt * 2
#处理yaw是否maintain
        if raw_cmd.spin:
            self.maintained_yaw = False
            cmd.yaw_ref = float(odometry.yaw)
        elif abs(raw_cmd.dyaw) < 0.005:
            if not self.maintained_yaw:
                self.yaw_maintain = float(odometry.yaw)
                self.maintained_yaw = True
            cmd.yaw_ref = self.yaw_maintain
        else:
            if not self.maintained_yaw:
                self.yaw_maintain = float(odometry.yaw)
                self.maintained_yaw = True
            cmd.dyaw_ref = raw_cmd.dyaw
            self.yaw_maintain += cmd.dyaw_ref * self.config.dt* 10
            cmd.yaw_ref = self.yaw_maintain

        return cmd


# 兼容旧 import；新代码优先使用 CmdUpdater。
Cmd = CmdUpdater

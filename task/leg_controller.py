# import math

# from control.lqr import GainScheduledLQR
# from utils.pid import PID
# from model.five_bar import FiveBarKinematics


# class LegController:
#     def __init__(self, side, config):
#         self.side, self.config = side, config
#         self.kinematics = FiveBarKinematics(config.leg, config.dt, side)
#         self.lqr = GainScheduledLQR()
#         # Original gains converted to time-aware PID form approximately.
#         self.length_pid = PID(700.0, 0.0, 0.01, config.dt, 100.0)

#     def update(self, motor_1, motor_2, wheel_position, wheel_velocity,
#                pitch, pitch_rate, target_length, target_position, target_velocity):
#         leg = self.kinematics.update(motor_1, motor_2, pitch, pitch_rate)
#         position = wheel_position * self.config.wheel_radius
#         velocity = wheel_velocity * self.config.wheel_radius
#         wheel_torque, hip_torque = self.lqr.update(
#             leg, position, velocity, target_position, target_velocity, pitch, pitch_rate)
#         axial_force = 4.0/max(math.cos(leg.theta), 0.2) + self.length_pid.update(leg.length, target_length)
#         hip_1, hip_2 = self.kinematics.virtual_to_joint_torque(
#             axial_force, hip_torque, self.config.hip_torque_limit)
#         return hip_1, hip_2, wheel_torque

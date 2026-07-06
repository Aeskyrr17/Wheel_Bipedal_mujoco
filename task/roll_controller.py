# import numpy as np


# class RollController:
#     def __init__(self, kp, min_length, max_length):
#         self.kp, self.min_length, self.max_length = kp, min_length, max_length

#     def targets(self, roll, base_length):
#         correction = self.kp * (0.0-roll)
#         left = np.clip(base_length-correction, self.min_length, self.max_length)
#         right = np.clip(base_length+correction, self.min_length, self.max_length)
#         return float(left), float(right)


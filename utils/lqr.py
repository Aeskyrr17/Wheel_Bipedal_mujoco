import numpy as np


POLY_COEFFICIENT = np.array([
 [635.852855,-133.635363,-50.923516,0.387987], [1967.300994,-1494.178758,344.621817,-13.691384],
 [112.968771,-29.467594,-8.645454,0.276152], [302.569026,-241.898339,57.949493,-2.113770],
 [313.900380,-111.142936,4.229136,-1.153871], [906.946695,-576.201838,119.175430,-5.726742],
 [397.606417,-145.981712,8.759654,-1.773861], [1426.561369,-835.355111,161.339682,-7.470983],
 [214.431806,-85.604193,-5.658215,6.843320], [-809.213632,229.580360,26.905963,7.722442],
 [6.319481,-2.298235,-1.392479,0.830905], [-144.708159,57.133242,-3.309786,1.121277],
])


class GainScheduledLQR:
    def gains(self, leg_length):
        length = float(leg_length)
        return np.array([((c[0]*length+c[1])*length+c[2])*length+c[3] for c in POLY_COEFFICIENT])

    def update(self, leg_state, position, velocity, target_position, target_velocity, pitch, pitch_rate):
        k = self.gains(leg_state.length)
        error = np.array([leg_state.theta, leg_state.theta_rate,
                          position-target_position, velocity-target_velocity, pitch, pitch_rate])
        return float(k[0::2] @ error), float(k[1::2] @ error)


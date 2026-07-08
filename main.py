import time
from pathlib import Path

import numpy as np

from config.robot_config import RobotConfig
from hardware.actuators import MujocoMotorInterface
from hardware.sensors import MujocoImuReader
from input.pygame_input import PygameInput
from simulation.mujoco_sim import MujocoSimulation
from task.controller import ControllerState, RobotController
from visualization.telemetry_viewer import TelemetryViewer


def check_timing_consistency(config, sim, root):
    coefficient_file = root / "config" / "lqr_poly_coefficients.npz"
    lqr_dt = float(np.load(coefficient_file)["dt"])
    mujoco_dt = float(sim.model.opt.timestep)
    tolerance = 1e-12

    if abs(config.dt - lqr_dt) > tolerance:
        raise ValueError(
            "config.dt 与 LQR 离散时间不一致："
            + str(config.dt)
            + " vs "
            + str(lqr_dt)
        )
    if abs(config.dt - mujoco_dt) > tolerance:
        raise ValueError(
            "config.dt 与 MuJoCo timestep 不一致："
            + str(config.dt)
            + " vs "
            + str(mujoco_dt)
        )


def main():
    root = Path(__file__).resolve().parent
    config = RobotConfig()
    motors = MujocoMotorInterface()
    imu = MujocoImuReader()
    controller = RobotController(config)
    controller.request_state(ControllerState.STAND)
    user_input = PygameInput()
    telemetry = TelemetryViewer(history_size=300, update_interval=5, enabled=True)
    visualization_count = 0
    visualization_sample_interval = 20
    last_spin_command = False

    with MujocoSimulation(root / "assets" / "mjcf" / "robot.xml") as sim:
        check_timing_consistency(config, sim, root)
        motors.bind_model(sim.model)



        while sim.running:
            started = time.perf_counter()
            command = user_input.update(sim.viewer.close)
            if last_spin_command and not command.spin:
                imu.reset_total_yaw()
            last_spin_command = command.spin

            if command.paused:
                sim.viewer.sync()
            else:
                motor_feedback = motors.read_feedback(sim.data)
                imu_feedback = imu.read_feedback(sim.data)
                motor_command = controller.update(command, motor_feedback, imu_feedback)
                motors.write_torque(sim.data, motor_command)
                if visualization_count % visualization_sample_interval == 0:
                    telemetry.add_sample(
                        sim.data.time,
                        motor_feedback,
                        imu_feedback,
                        controller,
                        motor_command,
                    )
                visualization_count += 1
                sim.step()

            remaining = config.dt - (time.perf_counter() - started)
            if remaining > 0.0:
                time.sleep(remaining)


if __name__ == "__main__":
    main()

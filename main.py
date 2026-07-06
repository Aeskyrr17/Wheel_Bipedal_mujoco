import time
from pathlib import Path

from config.robot_config import RobotConfig
from hardware.actuators import MujocoMotorInterface
from hardware.sensors import MujocoImuReader
from input.pygame_input import PygameInput
from simulation.mujoco_sim import MujocoSimulation
from task.controller import RobotController


def main():
    root = Path(__file__).resolve().parent
    config = RobotConfig()
    motors = MujocoMotorInterface()
    imu = MujocoImuReader()
    controller = RobotController(config)
    user_input = PygameInput()

    with MujocoSimulation(root / "assets" / "mjcf" / "robot.xml") as sim:
        while sim.running:
            started = time.perf_counter()
            command = user_input.update(sim.viewer.close)
            if command.paused:
                sim.viewer.sync()
            else:
                motor_feedback = motors.read_feedback(sim.data)
                imu_feedback = imu.read_feedback(sim.data)
                motor_command = controller.update(command, motor_feedback, imu_feedback)
                motors.write_torque(sim.data, motor_command)
                sim.step()

            remaining = config.dt - (time.perf_counter() - started)
            if remaining > 0.0:
                time.sleep(remaining)


if __name__ == "__main__":
    main()

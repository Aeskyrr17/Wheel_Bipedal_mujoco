"""实时曲线可视化。

WebAgg 会阻塞调用它的进程，所以这里把 matplotlib 放到独立进程中。
主 MuJoCo 控制循环只通过 Queue 发送采样数据，不会被网页服务阻塞。
"""

from collections import deque
import multiprocessing as mp
import os
import queue

import numpy as np


class TelemetryViewer:
    def __init__(self, history_size=500, update_interval=50, enabled=True):
        self.enabled = bool(enabled)
        self.history_size = int(history_size)
        self.update_interval = int(update_interval)
        self.step_count = 0

        self.queue = None
        self.process = None

        if self.enabled:
            self.queue = mp.Queue(maxsize=300)
            self.process = mp.Process(
                target=_telemetry_process_main,
                args=(self.queue, self.history_size, self.update_interval),
                daemon=True,
            )
            self.process.start()
            print("TelemetryViewer 已在独立进程启动。")

    def add_sample(
        self,
        sim_time,
        motor_feedback,
        imu_feedback,
        controller=None,
        motor_command=None,
    ):
        if not self.enabled:
            return
        if self.queue is None:
            return
        if self.process is not None and not self.process.is_alive():
            self.enabled = False
            print("TelemetryViewer 子进程已退出，自动关闭数据发送。")
            return

        sample = {
            "time": float(sim_time),
            "position": dict(motor_feedback.position),
            "velocity": dict(motor_feedback.velocity),
            "imu": {
                "roll": float(imu_feedback.roll),
                "pitch": float(imu_feedback.pitch),
                "yaw": float(imu_feedback.yaw),
                "total_yaw": float(imu_feedback.total_yaw),
            },
            "state": [0.0] * 6,
            "reference": {
                "target_position": 0.0,
                "target_velocity": 0.0,
            },
            "torque": {
                "tau_w_total": 0.0,
                "tau_l_total": 0.0,
            },
        }

        if controller is not None:
            sample["state"] = list(np.asarray(controller.observed_state, dtype=float))
            sample["reference"]["target_position"] = float(controller.position_reference)
            sample["reference"]["target_velocity"] = float(controller.target_velocity)
            sample["torque"]["tau_w_total"] = float(controller.last_common_wheel_torque)
            sample["torque"]["tau_l_total"] = float(controller.last_common_hip_torque)
        elif motor_command is not None:
            sample["torque"]["tau_w_total"] = float(
                motor_command.left_wheel + motor_command.right_wheel
            )

        try:
            self.queue.put_nowait(sample)
        except queue.Full:
            # 画图跟不上时丢一帧，绝不拖慢控制循环。
            pass


def _telemetry_process_main(data_queue, history_size, update_interval):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

    try:
        import matplotlib
        matplotlib.use("WebAgg", force=True)
        import matplotlib.pyplot as plt
    except Exception as error:
        print("TelemetryViewer 子进程初始化 matplotlib 失败：", error)
        return

    motor_names = [
        "right_phi1",
        "right_phi4",
        "right_wheel",
        "left_phi1",
        "left_phi4",
        "left_wheel",
    ]
    imu_names = ["roll", "pitch", "yaw"]
    state_names = ["x", "dx", "theta_l", "dtheta_l", "theta_b", "dtheta_b"]
    position_state_names = ["x", "dx"]
    attitude_state_names = ["theta_l", "dtheta_l", "theta_b", "dtheta_b"]
    reference_names = ["target_position", "target_velocity"]
    torque_names = ["tau_w_total", "tau_l_total"]

    time_history = deque(maxlen=history_size)
    position_history = _make_history(motor_names, history_size)
    velocity_history = _make_history(motor_names, history_size)
    imu_history = _make_history(imu_names, history_size)
    state_history = _make_history(state_names, history_size)
    reference_history = _make_history(reference_names, history_size)
    torque_history = _make_history(torque_names, history_size)

    plt.ion()
    figure, axes = plt.subplots(6, 1, figsize=(12, 13))
    figure.canvas.manager.set_window_title("Wheel Biped Telemetry")

    position_lines = {}
    velocity_lines = {}
    imu_lines = {}
    position_state_lines = {}
    attitude_state_lines = {}
    reference_lines = {}
    torque_lines = {}

    colors = ["r", "g", "b", "c", "m", "y"]
    for index in range(len(motor_names)):
        name = motor_names[index]
        color = colors[index % len(colors)]
        line, = axes[0].plot([], [], label=name, color=color)
        position_lines[name] = line
        line, = axes[1].plot([], [], label=name, color=color)
        velocity_lines[name] = line

    imu_colors = ["r", "g", "b"]
    for index in range(len(imu_names)):
        name = imu_names[index]
        line, = axes[2].plot([], [], label=name, color=imu_colors[index])
        imu_lines[name] = line

    for index in range(len(position_state_names)):
        name = position_state_names[index]
        line, = axes[3].plot([], [], label=name, color=colors[index % len(colors)])
        position_state_lines[name] = line

    for index in range(len(attitude_state_names)):
        name = attitude_state_names[index]
        line, = axes[4].plot([], [], label=name, color=colors[index % len(colors)])
        attitude_state_lines[name] = line

    reference_colors = ["tab:blue", "tab:green"]
    for index in range(len(reference_names)):
        name = reference_names[index]
        line, = axes[3].plot(
            [],
            [],
            linestyle=":",
            label=name,
            color=reference_colors[index],
        )
        reference_lines[name] = line

    torque_colors = ["k", "tab:orange"]
    for index in range(len(torque_names)):
        name = torque_names[index]
        line, = axes[5].plot(
            [],
            [],
            linestyle="--",
            label=name,
            color=torque_colors[index],
        )
        torque_lines[name] = line

    axes[0].set_title("Motor Positions (rad)")
    axes[1].set_title("Motor Velocities (rad/s)")
    axes[2].set_title("IMU Euler Angles (deg)")
    axes[3].set_title("LQR Position State and References")
    axes[4].set_title("LQR Leg/Body Angle State")
    axes[5].set_title("LQR Total Common Torques")
    for axis in axes:
        axis.grid(True)
        axis.legend(loc="upper right", fontsize="small")
    plt.tight_layout()

    step_counter = {"value": 0}

    def update_from_queue():
        received = 0
        while True:
            try:
                sample = data_queue.get_nowait()
            except queue.Empty:
                break
            _append_sample(
                sample,
                motor_names,
                imu_names,
                state_names,
                reference_names,
                torque_names,
                time_history,
                position_history,
                velocity_history,
                imu_history,
                state_history,
                reference_history,
                torque_history,
            )
            received += 1

        if received == 0:
            return

        step_counter["value"] += received
        if step_counter["value"] < update_interval:
            return
        step_counter["value"] = 0

        _refresh_plot(
            axes,
            time_history,
            position_lines,
            velocity_lines,
            imu_lines,
            position_state_lines,
            attitude_state_lines,
            reference_lines,
            torque_lines,
            position_history,
            velocity_history,
            imu_history,
            state_history,
            reference_history,
            torque_history,
        )
        figure.canvas.draw_idle()

    timer = figure.canvas.new_timer(interval=200)
    timer.add_callback(update_from_queue)
    timer.start()

    print("实时数据监控 WebAgg 已启动。请打开终端中 matplotlib 打印的 http://127.0.0.1 地址。")
    try:
        plt.show()
    except Exception as error:
        print("TelemetryViewer WebAgg 退出：", error)


def _make_history(names, history_size):
    result = {}
    for name in names:
        result[name] = deque(maxlen=history_size)
    return result


def _append_sample(
    sample,
    motor_names,
    imu_names,
    state_names,
    reference_names,
    torque_names,
    time_history,
    position_history,
    velocity_history,
    imu_history,
    state_history,
    reference_history,
    torque_history,
):
    time_history.append(float(sample["time"]))

    for name in motor_names:
        position_history[name].append(float(sample["position"][name]))
        velocity_history[name].append(float(sample["velocity"][name]))

    for name in imu_names:
        imu_history[name].append(np.degrees(float(sample["imu"][name])))

    for index in range(len(state_names)):
        state_history[state_names[index]].append(float(sample["state"][index]))

    for name in reference_names:
        reference_history[name].append(float(sample["reference"][name]))

    for name in torque_names:
        torque_history[name].append(float(sample["torque"][name]))


def _refresh_plot(
    axes,
    time_history,
    position_lines,
    velocity_lines,
    imu_lines,
    position_state_lines,
    attitude_state_lines,
    reference_lines,
    torque_lines,
    position_history,
    velocity_history,
    imu_history,
    state_history,
    reference_history,
    torque_history,
):
    if len(time_history) < 2:
        return

    time_values = list(time_history)
    for axis in axes:
        axis.set_xlim(time_values[0], time_values[-1])

    _update_lines(position_lines, position_history, time_values)
    _update_lines(velocity_lines, velocity_history, time_values)
    _update_lines(imu_lines, imu_history, time_values)
    _update_lines(position_state_lines, state_history, time_values)
    _update_lines(attitude_state_lines, state_history, time_values)
    _update_lines(reference_lines, reference_history, time_values)
    _update_lines(torque_lines, torque_history, time_values)

    for axis in axes:
        axis.relim()
        axis.autoscale_view(scalex=False, scaley=True)


def _update_lines(lines, history, time_values):
    for name, line in lines.items():
        line.set_data(time_values, list(history[name]))

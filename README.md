##

```bash
python -m pip install -r requirements.txt
```
在offlinetools/offline_lqr_fit.py中修改lqr参数
每次修改后运行
```bash
python offlinetools/offline_lqr_fit.py
```
数据会自动保存到.npz文件中，在lqr_update.py中自动读取

在task/controller中修改其余控制器的参数


# Wheel Bipedal New

这是从原项目提取可复用模型和 LQR 参数后，重新组织的最小控制框架。

## 运行

```bash
python -m pip install -r requirements.txt
python main.py
```

键盘焦点需要位于 Pygame 控制窗口：方向键控制前后/转向，`+/-` 调腿长，空格暂停。

## 分层

- `assets/mjcf`：复用的 MuJoCo 机器人和场景模型
- `config`：集中保存物理参数和控制周期
- `model`：数据类型与五连杆运动学
- `hardware`：MuJoCo 传感器/执行器边界及符号转换
- `control`：PID、LQR、VMC 单腿控制和整车协调
- `input`：键盘输入
- `simulation`：MuJoCo 生命周期
- `tools`：复用的 MATLAB LQR 计算和参数提取脚本

当前版本保留基础平衡和运动控制。离地检测只保留了命令字段，状态机尚未接入；应在基础控制验证后单独实现。

重新提取模型参数可运行：

```bash
python tools/robot_param_cal.py
```

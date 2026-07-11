# IM948 → Panthera-HT Competition Teleoperation

使用 IM948 手持 IMU 控制 Panthera-HT 六自由度机械臂末端的比赛用遥操作项目。

Windows 负责蓝牙连接 IM948；WSL/Linux 负责接收 UDP、运动学、逆解和 Panthera-HT 串口控制。IMU 的绝对初始位置不需要与机械臂对应：程序会先让机械臂进入固定初始姿态，再以随后收到的 IMU 静止样本作为零点。

> 注意：这是会驱动真实机械臂的代码。首次测试请清空工作空间、使夹爪远离人员和障碍物，并准备好 `Ctrl+C`。

## 功能

- IM948 BLE 主动上报采集，包含线加速度、陀螺仪、四元数、欧拉角与 offset。
- Windows → WSL UDP 实时转发，默认 60 Hz。
- 末端三维平移：以 IMU `offsetX/Y/Z` 为主，并用姿态补偿后的线加速度做短时辅助。
- 末端姿态：相对 IMU 姿态控制目标朝向，陀螺仪提供角速度参考。
- 阻尼逆运动学和六关节协调运动。
- 短时趋势预测（默认 50 ms），用于减少采集、网络与 IK 的固定延迟。
- 安全边界：相对初始末端位置 ±20 cm、关节角度/速度/力矩限制、IMU 数据超时保持当前姿态。
- 定时夹爪动作：启动后第 30 秒打开；8 秒后闭合；末端遥操作持续运行。

## 架构

```text
IM948 ─BLE─> Windows: 9_imu_ble_capture.py
                         │ UDP JSON, 60 Hz
                         ▼
WSL/Linux: 8_imu_cartesian_control.py ─串口/CAN─> Panthera-HT
                         │
                         └─ FK / IK / safety / gripper schedule
```

本目录是比赛项目入口；已验证的核心实现仍位于 SDK 工作区的 `scripts/`，以避免复制出两份控制器。

| 组件 | 作用 |
| --- | --- |
| `../scripts/8_imu_cartesian_control.py` | WSL/Linux 端实时机械臂控制 |
| `../scripts/9_imu_ble_capture.py` | Windows 端 IM948 BLE 采集与 UDP 转发 |
| `../scripts/10_imu_udp_receiver.py` | UDP 诊断与 CSV 记录，不控制机械臂 |
| `../scripts/run_live_imu_robot.sh` | 比赛控制一键启动参数 |
| `../scripts/deploy_imu_ble_to_windows.sh` | 从 WSL 更新 Windows `E:` 下的采集脚本与启动器 |

## 环境

### WSL/Linux（机械臂端）

在 Panthera SDK 的 Python 环境中安装项目依赖，并确认已安装 SDK 自身依赖（`pinocchio`、`numpy`、`scipy` 等）。当前用户必须有访问串口的权限：

```bash
sudo usermod -aG dialout $USER
```

执行后需要重新打开 WSL 终端，运行 `id` 确认输出中有 `dialout`。

### Windows（IMU 端）

安装 Python 与 BLE 依赖：

```cmd
py -m pip install bleak
```

Windows 原生运行 BLE；不要在 WSL 内直接扫描笔记本蓝牙。

## 首次配置

1. 在 Windows 打开 IM948。
2. 在 WSL 查询地址：

   ```bash
   hostname -I
   ```

   当前配置使用 `172.16.20.170:5005`。若 WSL IP 改变，修改 `../scripts/run_im948_ble_to_wsl.cmd` 中的 `--udp-host`。
3. 将 Windows 端文件部署到 `E:`：

   ```bash
   cd /home/jk/Panthera-HT_SDK-main/panthera_python
   bash scripts/deploy_imu_ble_to_windows.sh
   ```
4. 如果 IM948 的 MAC 地址改变，修改 `scripts/run_im948_ble_to_wsl.cmd` 中的 `--address`。当前设备地址为 `24:05:E0:C8:9D:C6`，通知 handle 为 `7`，写 handle 为 `5`。

## 运行

### 1. 可选：先检查 UDP 数据

WSL 终端运行：

```bash
cd /home/jk/Panthera-HT_SDK-main/panthera_python
python scripts/10_imu_udp_receiver.py --port 5005
```

Windows 双击 `E:\run_im948_ble_to_wsl.cmd`。WSL 应持续显示 `offset=(x, y, z)`。

完成后按 `Ctrl+C` 停止诊断程序；实时控制与诊断程序不能同时监听 `5005`。

### 2. 运行机械臂遥操作

先在 Windows 双击：

```text
E:\run_im948_ble_to_wsl.cmd
```

再在 WSL 运行：

```bash
cd /home/jk/Panthera-HT_SDK-main/panthera_python
bash imu_teleop_competition/run_robot.sh
```

控制器依次执行：

1. 机械臂移动到固定安全关节姿态 `[0, 0.5, 0.6, 0, 0, 0]`。
2. 清除移动期间积压的 UDP 包。
3. 连续接收 20 帧静止 IMU 数据，建立 offset、加速度、陀螺仪和姿态零点。
4. 开始平移、旋转和趋势预测控制。
5. 从程序启动开始计时，30 秒打开夹爪，38 秒闭合夹爪。

任何时刻按 `Ctrl+C`，程序会保持当前关节姿态，不会自动回零。

## 当前比赛参数

`run_robot.sh` 使用如下现场参数：

| 项目 | 值 |
| --- | --- |
| 最大末端平移速度 | `0.06 m/s` |
| 相对初始位置边界 | 每轴 `±0.20 m` |
| 最大末端角速度 | `0.30 rad/s` |
| 最大相对姿态 | `±25°` |
| 平移滤波系数 | `0.65` |
| 平移死区 | `2 mm` |
| 加速度辅助权重 | `0.25` |
| 加速度死区 | `0.12 m/s²` |
| 预测时长 | `50 ms` |
| 预测趋势平滑 | `0.35` |

不要把 `--max-linear-speed` 或关节速度限制设为无限大。真实机械臂仍需要速度、工作空间、关节和力矩边界。

## 坐标映射与标定

当前默认映射是：

```text
--axis-map x,y,z
```

它表示 IMU 世界坐标轴暂时直接对应机械臂基座轴。实际装配通常不同。做单轴实验：分别沿 IMU 的 +X、+Y、+Z 小幅移动/转动，观察机械臂末端的实际方向；再修改为右手系映射，例如 `-y,x,z`。

一个映射必须每个轴只出现一次，且行列式为 `+1`。只翻转一个轴不是合法右手系，应同时交换或翻转两个轴。

## 调参

- 延时仍明显：优先将 `--live-prediction-seconds` 从 `0.05` 增至 `0.08`；最大不要超过 `0.15`，否则快速停手会过冲。
- 静止时抖动：提高 `--live-position-deadband`，或降低 `--live-position-alpha`。
- 某个水平轴平移不敏感：检查 axis map，再小幅提高 `--live-accel-assist`；不要首先放大 offset。
- 姿态抖动：提高 `--live-rotation-deadband-deg`；首次建议维持 `2°`。
- 夹爪定时：通过 `--gripper-open-at` 和 `--gripper-close-after` 调整。设为负数可以禁用自动动作。

## 安全与故障处理

- 机械臂未打开串口：检查用户是否在 `dialout` 组、`/dev/ttyACM*` 是否存在、是否被其他进程占用。
- WSL 不显示 UDP：检查 Windows 启动器中的 WSL IP、Windows 防火墙和端口 `5005`。
- BLE 收到 0 帧：必须使用 `--im948-stream`，该模式会向 IM948 写入主动上报命令；仅订阅 notify 特征不会自动开始上报。
- IK 无解：程序保持上一帧。立即减小手部动作；不要绕过关节或工作空间限制。

## 开源发布前检查

- 不提交 `scripts/im948_udp_raw.csv`、IMU 原始记录、IP 地址、设备 MAC、实验视频或机器人参数中的敏感信息。
- 确认 Panthera SDK、URDF、网格与电机 SDK 的许可证允许再发布；不确定时将它们作为外部依赖说明，不复制进仓库。
- 提交前将 Windows 启动器中的设备 MAC 与 WSL IP 替换为占位符。


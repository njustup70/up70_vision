# RGB-D 俯视视觉 → 机械臂本地联调手册（Orbbec Gemini 336L）

面向机械臂本地单机联调（Ubuntu 22.04 / ROS 2 Humble / Python 3.10 / **Orbbec Gemini 336L** 俯视拍摄，与主仓库 `main` 使用同一款相机及 `orbbec_camera` 驱动）。不经过主逻辑工控机，直接在机械臂电脑上同时启动机械臂模块与本视觉模块。

---

## 1. 目录结构

```text
vision_lib/
  vision/            # 纯 Python：Orbbec 零畸变 D2C 彩深校正、多帧中值降噪、俯视几何定位、YOLO+HSV
  vision_depth/      # ROS 2 节点、Orbbec Gemini 336L 启动文件与参数配置
  vision_interfaces/ # 自定义消息 ArmTargets.msg
  pyproject.toml
  requirements.txt
configs/
  arm_vision.yaml    # 地面摆放数字编号映射表与塔顶高度阈值（直接改数字即可）
  color_thresholds.yaml
models/
  SHA256SUMS         # 配套放入 yolov8n_geminiarm_v2.onnx 与 yolov8n_geminiarm_v2.names.json
arm_demo/
  arm_client_example.py
```

---

## 2. 环境准备与编译

1. **安装 ROS 2 依赖与 Orbbec Gemini 336L 驱动**（USB 3.0 连接 Gemini 336L）：
   - 先安装基础 ROS 2 消息与可视化包：
     ```bash
     sudo apt update
     sudo apt install -y ros-humble-geometry-msgs ros-humble-visualization-msgs ros-humble-rviz2
     ```
   - 安装并 source `orbbec_camera`（`OrbbecSDK_ROS2`，已验证 2.9.3 / 2.10.7，与主仓库环境一致），并确认可执行：
     ```bash
     ros2 launch orbbec_camera gemini_330_series.launch.py --show-args
     ```
2. **校验模型权重**（模型不进 Git，请将 `yolov8n_geminiarm_v2.onnx` 与 `yolov8n_geminiarm_v2.names.json` 放入 `models/`）：
   ```bash
   cd models && sha256sum -c SHA256SUMS && cd ..
   ```
3. **安装 Python 运行依赖并编译 ROS 2 包**（在交接目录根目录执行）：
   ```bash
   source /opt/ros/humble/setup.bash
   rosdep install --from-paths vision_lib --ignore-src --rosdistro humble -y
   python3 -m pip install -r vision_lib/requirements.txt
   python3 -m pip install --no-deps -e vision_lib
   colcon --log-base log-arm build --base-paths vision_lib \
     --packages-up-to vision_depth --build-base build-arm --install-base install-arm
   source install-arm/setup.bash
   ```

---

## 3. 初始相机开启方式

在交接目录根目录执行（确保相对路径能找到 `models/` 与 `configs/`）：

```bash
# 带 OpenCV 调试窗口启动（默认常开待机，transport:=inherit 直接复用本机 ROS 2 通信）
ros2 launch vision_depth rgbd_arm.launch.py

# 无显示器环境（只跑服务等机械臂调用）
ros2 launch vision_depth rgbd_arm.launch.py headless:=true

# 同时打开 RViz 可视化
ros2 launch vision_depth rgbd_arm.launch.py rviz:=true
```

启动后 Gemini 336L 以 `aligned` 模式（帧同步 + 软件 D2C 对齐到彩色网格）保持常开同步（默认待机不乱发旧坐标），默认订阅 `/camera/color/image_raw` 与 `/camera/depth/image_raw`（及其对应的 `camera_info`）。若修改了 `camera_name` 或相机档位，请调整 `vision_lib/vision_depth/config/rgbd_capture.yaml` 与 `vision_lib/vision_depth/config/rgbd_arm.yaml` 并重新 `colcon build`。

---

## 4. 命令相机拍摄照片的方式

底盘到位停稳后，可通过以下任意方式命令相机拍摄一次照片并发布结果：

1. **调试窗口按键触发（本地测试最快）**：
   - **`Space` / `C`**：通过 `/rgbd_arm/capture` 触发一次拍照（清空旧帧，连拍 5 帧融合计算并发布一次话题）
   - **`P`**：切换 `/rgbd_arm/set_continuous` 连续预览模式
   - **`D`**：开关深度图 | **`M`**：开关上表面掩码 | **`S`**：保存快照 | **`Q` / `Esc`**：退出
2. **命令行 Trigger 服务触发**：
   ```bash
   ros2 service call /rgbd_arm/capture std_srvs/srv/Trigger {}
   ```
3. **机械臂代码触发与订阅**：参考 [arm_demo/arm_client_example.py](arm_demo/arm_client_example.py)。

---

## 5. 对外 ROS 2 话题说明

- **话题名**：`/rgbd_arm/targets`
- **消息类型**：`vision_interfaces/msg/ArmTargets`（QoS：`RELIABLE` / `VOLATILE` / `KEEP_LAST(1)`）
- **坐标系与单位**：`header.frame_id` 为相机彩色光学坐标系（默认 `camera_color_optical_frame`，**X 向右、Y 向下、Z 向前**），坐标单位为**米（m）**。

核心字段：

| 字段 | 类型 | 含义 |
|---|---|---|
| `header.stamp` | `builtin_interfaces/Time` | 图像采集时间戳（代表帧深度图时间，`sec` + `nanosec`，与 3D 观测时刻对齐） |
| `timestamp_ns` | `int64` | 图像采集时间戳（纳秒整数，与 `header.stamp` 一致，便于直接读取） |
| `left_top_valid` / `right_top_valid` | `bool` | 左右塔顶是否有效检出 |
| `left_top_center` / `right_top_center` | `geometry_msgs/Point` | 左右两个塔顶**上表面中心**坐标（相机光学系，单位 `m`） |
| `left_top_normal` / `right_top_normal` | `geometry_msgs/Vector3` | 上表面朝向相机的单位法向 |
| `left_block_state` / `right_block_state` | `uint8` | 左右两个地面物块的摆放状况数字编码 |

地面物块默认编号（可在 [configs/arm_vision.yaml](configs/arm_vision.yaml) 的 `ground_state_mapping` 中**自行指定数字**，改后重启生效）：

| 默认数字 | 状态键名 | 含义 |
|---|---|---|
| `0` | `absent` / `unknown` | 该侧地面无物块或无法判断 |
| `1` | `top_red_only` | 200 mm 塔顶：纯红朝上 |
| `2` | `top_blue_only` | 200 mm 塔顶：纯蓝朝上 |
| `3` | `top_split_red_left` | 200 mm 塔顶：俯视红蓝对半，红左蓝右 |
| `4` | `top_split_blue_left` | 200 mm 塔顶：俯视红蓝对半，蓝左红右 |
| `5` | `top_split_red_up` | 200 mm 塔顶：俯视红蓝对半，红上蓝下 |
| `6` | `top_split_blue_up` | 200 mm 塔顶：俯视红蓝对半，蓝上红下 |
| `7` | `block_red` | 350 mm 纯红方块 |
| `8` | `block_blue` | 350 mm 纯蓝方块 |

---

## 6. 减小误差与底盘 ±50 mm XY 矫正说明

1. **视觉侧降噪与去偏**：Gemini 336L 运行于 `848x480@30` `aligned` 模式（`enable_frame_sync:=true`、`depth_registration:=true`、`enable_depth_scale:=true`），关闭 `spatial` / `temporal` / `hole_filling` 等插值后处理以保留边缘原始深度；触发拍照后连采 **5 帧**做逐像素时间中值滤波与多帧检测框共识；对上表面掩码腐蚀去飞点后，在平面二维坐标系拟合最小外接矩形求**几何中心**（不受局部反光孔洞与透视密度偏差拉偏）。
2. **机械臂矫正建议**：底盘停稳后再调用 `/rgbd_arm/capture`；将 `/rgbd_arm/targets` 给出的相机光学系坐标通过手眼标定 TF 转换到机械臂基座系后，直接用于补偿底盘 `±50 mm` XY 误差。

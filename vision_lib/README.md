# RGB-D 俯视视觉 → 机械臂本地联调手册（Orbbec Gemini 336L）

面向机械臂本地单机联调（Ubuntu 22.04 / ROS 2 Humble / Python 3.10 / **Orbbec Gemini 336L** 俯视拍摄，与主仓库 `main` 使用同一款相机及 `orbbec_camera` 驱动）。不经过主逻辑工控机，直接在机械臂电脑上同时启动机械臂模块与本视觉模块。

---

## 1. 目录结构

```text
vision_lib/
  vision/            # 纯 Python：Orbbec 零畸变 D2C 彩深校正、多帧中值降噪、固定正方形 L-Shape、YOLO+HSV
  vision_depth/      # ROS 2 节点、Orbbec Gemini 336L 启动文件与参数配置
  vision_interfaces/ # 自定义消息 ArmTarget.msg / ArmTargets.msg
  pyproject.toml
  requirements.txt
configs/
  arm_vision.yaml    # 吸盘目标状态编号映射表、固定正方形与净空参数
  color_thresholds.yaml
models/
  SHA256SUMS                         # 权重哈希校验清单
  yolov8n_arm_top_obb.onnx           # 已随交接分支直接附带（单类 top 旋转框）
  yolov8n_arm_top_obb.names.json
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
2. **校验模型权重**（已直接附带在交接分支 `models/` 下，拉取后即可使用）：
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
# 带 OpenCV 调试窗口启动（默认固定 ROS_DOMAIN_ID=74 对齐实机控制台，transport:=inherit）
ros2 launch vision_depth rgbd_arm.launch.py

# 无显示器环境（只跑服务等机械臂调用）
ros2 launch vision_depth rgbd_arm.launch.py headless:=true

# 同时打开 RViz 可视化（若需切换通信域或继承终端，可传 ros_domain_id:=<编号|inherit>）
ros2 launch vision_depth rgbd_arm.launch.py rviz:=true
```

启动后 Gemini 336L 以 `aligned` 模式（帧同步 + 软件 D2C 对齐到彩色网格）保持常开同步（默认待机不乱发旧坐标），默认订阅 `/camera/color/image_raw` 与 `/camera/depth/image_raw`（及其对应的 `camera_info`），并将相机驱动、`rgbd_arm_node` 与 `rviz2` 统一运行在 **`ROS_DOMAIN_ID=74`**。若此前已启动旧版视觉进程，需停止后重新启动才会切换到域 `74`；若修改了 `camera_name` 或相机档位，请调整 `vision_lib/vision_depth/config/rgbd_capture.yaml` 与 `vision_lib/vision_depth/config/rgbd_arm.yaml` 并重新 `colcon build`。

---

## 4. 命令相机拍摄照片的方式

底盘到位停稳后，可通过以下任意方式命令相机拍摄一次照片并发布结果：

1. **调试窗口按键触发（本地测试最快）**：
   - **`Space` / `C`**：通过 `/rgbd_arm/capture` 触发一次拍照（清空旧帧，连拍 5 帧融合计算并发布一次话题）
   - **`P`**：切换 `/rgbd_arm/set_continuous` 连续预览模式
   - **`D`**：开关深度图 | **`M`**：开关上表面掩码 | **`G`**：开关 3D 拟合框/采样框 | **`S`**：保存快照 | **`Q` / `Esc`**：退出
2. **命令行 Trigger 服务触发**（另开终端调试前请先对齐通信域 `ROS_DOMAIN_ID=74`）：
   ```bash
   export ROS_DOMAIN_ID=74
   ros2 service call /rgbd_arm/capture std_srvs/srv/Trigger {}
   ```
3. **机械臂代码触发与订阅**：参考 [arm_demo/arm_client_example.py](arm_demo/arm_client_example.py)（未设置环境变量时默认连接域 `74`）。

---

## 5. 对外 ROS 2 话题说明

- **话题名**：`/rgbd_arm/targets`
- **消息类型**：`vision_interfaces/msg/ArmTargets`（QoS：`RELIABLE` / `VOLATILE` / `KEEP_LAST(1)`）
- **坐标系与单位**：`header.frame_id` 为相机彩色光学坐标系（默认 `camera_color_optical_frame`，**X 向右、Y 向下、Z 向前**），坐标单位为**米（m）**，角度单位为**弧度（rad）**。
- **偏航角约定**：绕光学 `+Z` 轴右手定则（`atan2(dy, dx)`：`0` 指向 `+X` 右侧、`+pi/2` 指向 `+Y` 下方、`-pi/2` 指向 `-Y` 上方、`±pi` 指向 `-X` 左侧）。

顶层消息 `ArmTargets` 字段：

| 字段 | 类型 | 含义 |
|---|---|---|
| `header` | `std_msgs/Header` | 采集时间戳（代表帧深度图时间）与光学坐标系 |
| `targets` | `ArmTarget[]` | 视野内合格地面物块（按 `graspable=True` 优先 → `center.x` 从左到右排列） |
| `status_text` | `string` | 单行状态摘要，方便现场排查 |

单个目标 `ArmTarget` 核心字段：

| 字段 | 类型 | 含义 |
|---|---|---|
| `state` | `uint8` | 物块类别与颜色状态编号（`0~5`，可在 [configs/arm_vision.yaml](configs/arm_vision.yaml) 自定义） |
| `center` | `geometry_msgs/Point` | 吸盘吸附点 / 顶面物理中心 `(x, y, z)`（相机光学系，单位 `m`） |
| `yaw_rad` | `float32` | `STATE_TOP_SPLIT` 时为 `[-pi, pi)`（蓝→红有向角）；其余纯色状态为 `[-pi/4, pi/4)`（边线回正角） |
| `graspable` | `bool` | 吸盘安全门控（倾角合格、中心支撑完整、正方形拟合残差小、上方 55 mm 净空无遮挡） |

默认 `state` 编号表：

| 默认数字 | 常量 / 状态键名 | 含义 |
|---|---|---|
| `0` | `STATE_UNKNOWN` / `unknown` | 颜色或朝向不确定 |
| `1` | `STATE_TOP_RED` / `top_red` | 200 mm 塔顶：纯红朝上（`yaw_rad` 在 `[-pi/4, pi/4)`） |
| `2` | `STATE_TOP_BLUE` / `top_blue` | 200 mm 塔顶：纯蓝朝上（`yaw_rad` 在 `[-pi/4, pi/4)`） |
| `3` | `STATE_TOP_SPLIT` / `top_split` | 200 mm 塔顶：红蓝对半朝上（`yaw_rad` 在 `[-pi, pi)`，蓝半区指向红半区） |
| `4` | `STATE_BLOCK_RED` / `block_red` | 350 mm 纯红方块（`yaw_rad` 在 `[-pi/4, pi/4)`） |
| `5` | `STATE_BLOCK_BLUE` / `block_blue` | 350 mm 纯蓝方块（`yaw_rad` 在 `[-pi/4, pi/4)`） |

---

## 6. 减小误差、旋转角求法与底盘矫正说明

1. **视觉侧降噪与 3D L-Shape 偏航角**：Gemini 336L 运行于 `848x480@30` `aligned` 模式（`enable_frame_sync:=true`、`depth_registration:=true`、`enable_depth_scale:=true`），关闭 `spatial` / `temporal` / `hole_filling` 等插值后处理以保留边缘原始深度；触发拍照后连采 **5 帧**做逐像素时间中值滤波与多帧检测框共识；对上表面腐蚀并反投影到 3D 顶面平面后，用**固定边长（200 / 350 mm）L-Shape 正方形拟合**求真实物理中心与边线角，红蓝对半塔顶再结合内缩 70% 核心区的蓝→红向量恢复 `[-pi, pi)` 有向角。
2. **机械臂矫正建议**：底盘停稳后再调用 `/rgbd_arm/capture`；将 `/rgbd_arm/targets` 给出的 `center` 通过手眼标定 TF 转到机械臂基座系补偿 XY 偏移，并直接读取 `yaw_rad` 与 `state` 执行对应的吸取、旋转对齐或翻转动作。

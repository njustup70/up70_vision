# UP70 俯视视觉（机械臂本地联调分支）

本分支（`feat/arm-rgbd-handoff`，基于 `main` 并参考主逻辑交付设计）面向**机械臂本地单机联调**：不经过主逻辑工控机，直接在机械臂同学的 Ubuntu / ROS 2 Humble 电脑上同时运行机械臂模块与 **Intel RealSense D435i** 俯视视觉节点。

---

## 1. 环境准备与编译

1. **安装系统与 ROS 2 依赖**（Ubuntu 22.04 / ROS 2 Humble，USB 3.0 连接 D435i）：
   ```bash
   sudo apt update
   sudo apt install -y ros-humble-realsense2-camera ros-humble-vision-msgs \
     ros-humble-geometry-msgs ros-humble-visualization-msgs ros-humble-rviz2
   ```
2. **安装 Python 依赖与本地包**（在仓库根目录执行；ROS 2 Humble 下请保持 `numpy<2` 以兼容系统 ROS 扩展）：
   ```bash
   python3 -m pip install 'numpy<2' -r requirements.txt
   python3 -m pip install --no-deps -e .
   ```
3. **放入 YOLO 模型权重**（模型不进 Git，请向视觉组取得 `yolov8n_mix4.onnx` 与 `yolov8n_mix4.names.json` 放入 `knowledge/models/`）：
   ```text
   knowledge/models/yolov8n_mix4.onnx
   knowledge/models/yolov8n_mix4.names.json
   ```
4. **编译 ROS 2 工作空间**：
   ```bash
   source /opt/ros/humble/setup.bash
   cd ros2_ws
   colcon build --packages-up-to vision_depth --symlink-install
   source install/setup.bash
   cd ..
   ```

---

## 2. 初始相机开启方式

在仓库根目录启动 D435i 驱动与俯视视觉节点（**相机常开待机**，维持曝光与双流时间同步，等待拍照命令，默认 `transport:=inherit` 直接复用本机 ROS 2 通信，无需 Zenoh router）：

```bash
# 带 OpenCV 调试窗口启动（推荐本地调试）
ros2 launch vision_depth rgbd_arm.launch.py

# 无显示器环境 / 仅后台服务运行
ros2 launch vision_depth rgbd_arm.launch.py headless:=true

# 同时打开 RViz 查看三维点与法向
ros2 launch vision_depth rgbd_arm.launch.py rviz:=true
```

> 若提示 `realsense2_camera` 话题在 `/camera/camera/...` 下（不同版本驱动默认命名空间差异），可核对 `ros2 topic list | grep aligned_depth` 后修改 `ros2_ws/src/vision_depth/config/rgbd_arm.yaml`。

---

## 3. 命令相机拍摄照片的方式

底盘到位停稳后，可通过以下任意一种方式命令相机完成一次拍照与发布：

1. **调试窗口按键触发（本地调试最方便）**：
   - **`Space` 或 `C`**：触发一次 `/rgbd_arm/capture` 拍照（清空旧帧，连拍 5 帧融合计算并发布一次话题）
   - **`P`**：切换连续实时识别预览模式（对应服务 `/rgbd_arm/set_continuous`）
   - **`D`**：显示/隐藏深度伪彩图 | **`M`**：显示/隐藏上表面掩码 | **`S`**：保存当前快照到 `output/arm_vision/` | **`Q`/`Esc`**：退出
2. **命令行 Trigger 服务触发**：
   ```bash
   ros2 service call /rgbd_arm/capture std_srvs/srv/Trigger {}
   ```
3. **机械臂代码调用示例**：参考 [lab/arm_client_example.py](lab/arm_client_example.py)，先等待 `/rgbd_arm/capture` 完成一次拍照，再读取 `/rgbd_arm/targets` 最新消息。

---

## 4. 对外发布的 ROS 2 话题

节点对外发布单一汇总话题：

- **话题名**：`/rgbd_arm/targets`
- **消息类型**：`vision_interfaces/msg/ArmTargets`（QoS：`RELIABLE` / `VOLATILE` / `KEEP_LAST(1)`）
- **坐标系与单位**：`header.frame_id` 为相机彩色光学坐标系（默认 `camera_color_optical_frame`，**X 向右、Y 向下、Z 向前**），坐标单位为**米（m）**。

主要字段说明：

| 字段 | 类型 | 含义 |
|---|---|---|
| `left_top_valid` / `right_top_valid` | `bool` | 左右塔顶是否成功识别 |
| `left_top_center` / `right_top_center` | `geometry_msgs/Point` | 左右两个塔顶**上表面中心**坐标（相机光学系，单位 `m`） |
| `left_top_normal` / `right_top_normal` | `geometry_msgs/Vector3` | 塔顶上表面朝向相机的单位法向 |
| `left_block_state` / `right_block_state` | `uint8` | 左右两个地面物块的摆放状况数字编码 |
| `left_block_label` / `right_block_label` | `string` | 对应的状态名称（便于日志核对） |

### 地面物块摆放状况默认编号（可自行指定）

所有编号均在 [configs/arm_vision.yaml](configs/arm_vision.yaml) 的 `ground_state_mapping` 中集中配置，**直接修改数字即可，无需改代码**：

| 默认数字 | 状态键名 | 物理含义 |
|---|---|---|
| `0` | `absent` / `unknown` | 该侧无地面物块或颜色/朝向不确定 |
| `1` | `top_red_only` | 200 mm 塔顶：纯红朝上 |
| `2` | `top_blue_only` | 200 mm 塔顶：纯蓝朝上 |
| `3` | `top_split_red_left` | 200 mm 塔顶：俯视见红蓝对半，红左蓝右 |
| `4` | `top_split_blue_left` | 200 mm 塔顶：俯视见红蓝对半，蓝左红右 |
| `5` | `top_split_red_up` | 200 mm 塔顶：俯视见红蓝对半，红上蓝下 |
| `6` | `top_split_blue_up` | 200 mm 塔顶：俯视见红蓝对半，蓝上红下 |
| `7` | `block_red` | 350 mm 纯红方块 |
| `8` | `block_blue` | 350 mm 纯蓝方块 |

> 塔顶与地面物块默认通过背景地面 RANSAC 拟合高度分离（离地 `>= 0.40 m` 为塔顶，`0.08~0.40 m` 为地面物块），可在 [configs/arm_vision.yaml](configs/arm_vision.yaml) 中按现场高度与 `nominal_ground_z_m` 调整；HSV 颜色阈值在 [configs/color_thresholds.yaml](configs/color_thresholds.yaml)。

---

## 5. 精度保证与底盘 ±50 mm 误差矫正注意事项

1. **视觉精度保障**：
   - D435i 配置于最佳基线分辨率 `848x480@30`，开启红外散斑投射并关闭 `hole_filling_filter`（消除物体顶面边缘与地面之间的插值飞点）。
   - 触发拍照后采集连续 **5 帧**同步图对做逐像素有效时间中值滤波与多帧框共识，去除单帧深度噪声。
   - 像素去畸变反投影后，仅取顶层平面内点并腐蚀 1 px 边缘，再在平面局部二维坐标系拟合最小外接矩形（`cv2.minAreaRect`）求**上表面几何中心**，避免透视密度偏差与局部空洞拉偏中心。
2. **机械臂矫正 ±50 mm XY 底盘误差建议**：
   - 务必在**底盘停稳后**调用 `/rgbd_arm/capture`，节点会自动清空触发前的旧缓存队列。
   - 本节点输出为**相机光学系**下的精确坐标（`m`）；机械臂控制前须先通过**手眼标定**获取 `camera_color_optical_frame -> arm_base` 的静态 TF 变换，将 `left_top_center` / `right_top_center` 转换到机械臂基座系后再执行 XY 偏置补偿。

---

## 6. 仓库其余目录说明

本分支保留了原 `main` 分支的 `vision/`、`ros2_ws/`、`lab/`、`knowledge/` 与 `tests/`（详见 [knowledge/docs/README.md](knowledge/docs/README.md)）。调试无硬件单测可运行：

```bash
python3 -m pytest tests/test_architecture.py tests/test_arm_overhead.py tests/test_arm_node_unit.py -q
```

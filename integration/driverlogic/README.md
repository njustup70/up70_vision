# RGB-D → driverLogic_2027 交接上手手册

活文档。面向 `driverLogic` 仓库的 **`driverLogic_2027`** 分支（Humble / Python 3.10 / Zenoh 环境）。

## 1. 从 `main` 导出交付包

在视觉仓库根目录执行导出命令（输出目录必须不存在）：

```bash
python3 lab/export_driverlogic.py --out /tmp/rgbd-handoff \
  --model-dir knowledge/models
```

没有本地模型时可省略 `--model-dir`，部署前另行取得配套 `yolov8n_v9clean.onnx` 与 `yolov8n_v9clean.names.json`。导出目录结构如下：

```text
vision_lib/
  vision/
  vision_depth/
  vision_interfaces/
  pyproject.toml
  requirements.txt
configs/
mainlogic/
models/
  SHA256SUMS
COLCON_IGNORE
```

`MANIFEST.json` 与根目录 `SHA256SUMS` 记录本次导出的实际文件哈希；模型文件不提交 Git。

## 2. 放入主逻辑工作空间

将 `vision_lib/` 放到主逻辑工作空间的 `src/vision_lib/`。将 `configs/`、`models/` 和根目录的 `COLCON_IGNORE` 放到 `src/rgbd/`。有现成的同名目录时，先核对并合并本地改动。主逻辑的 `docker/R2n_compose.yml` 会挂载这三个目录，并在视觉容器中编译 `vision_depth` 和 `vision_interfaces`。

把配套的 `yolov8n_v9clean.onnx` 和 `yolov8n_v9clean.names.json` 放到 `src/rgbd/models/`，再从该目录运行 `sha256sum -c SHA256SUMS`。视觉 YAML 的模型和 HSV 配置路径相对于启动目录解析。Compose 的工作目录已包含对应的 `models/` 和 `configs/` 挂载。

在 Docker 仓库的 `codex/rgbd-camera-env` 分支上运行 `bash ros2/image_handle/rgbd/build.bash`，构建 Compose 使用的 `up70docker/rc2027:driverLogic-rgbd`。镜像预装 Python 运行依赖。使用其他 Humble 环境时，在载入 ROS 环境后执行以下命令，补齐 Python 依赖并编译 ROS 包：

```bash
export LOGIC_ROOT="$HOME/ros2_ws"
cd "$LOGIC_ROOT"
source /opt/ros/humble/setup.bash
rosdep install --from-paths src/vision_lib --ignore-src --rosdistro humble -y
python3 -m pip install -r src/vision_lib/requirements.txt
python3 -m pip install --no-deps -e src/vision_lib
colcon --log-base log-rgbd build --base-paths src/vision_lib \
  --packages-up-to vision_depth --build-base build-rgbd --install-base install-rgbd
source install-rgbd/setup.bash
```

手动启动相机前，确认环境能运行 `ros2 launch orbbec_camera gemini_330_series.launch.py --show-args`。采集配置最初按 Orbbec 2.9.3 校对，当前镜像构建已确认 Orbbec 2.10.7 声明了全部 25 项透传参数。同步、D2C 和深度单位仍需用 Gemini 实机确认。

## 3. 启动与只读联调

在主逻辑仓库根目录启动现有 Zenoh router 和视觉服务：

```bash
docker compose -f docker/R2n_compose.yml up -d zenoh_service vision_service
docker compose -f docker/R2n_compose.yml logs -f zenoh_service vision_service
```

主逻辑 Compose 使用 host 网络。视觉服务以 `transport:=inherit` 启动，继承 `rmw_zenoh_cpp`、domain 0 和禁用共享内存的配置，并连接同一个 router。相机 launch 和查看器 launch 手动启动时默认选择 `transport:=zenoh`，路由和 domain 仍取自运行环境。视觉侧默认 `start_enabled:=false`（相机保持常开，但等待 `/rgbd_side/set_enabled` 开启后才执行检测与平面拟合）；手动启动只读联调时，请从包含配套目录的 `src/rgbd/` 运行 `ros2 launch vision_depth rgbd_side_viewer.launch.py headless:=true start_enabled:=true`，也可在启动后调用 `ros2 service call /rgbd_side/set_enabled std_srvs/srv/SetBool "{data: true}"`（GUI 模式下可按空格键通过同一 service 切换）。识别 launch 默认启动一份 Gemini 驱动。使用已有驱动时加 `start_camera:=false`，并提供匹配的对齐彩深及两路 CameraInfo。

从主逻辑仓库根目录打开用于只读联调的主逻辑容器终端：

```bash
docker compose -f docker/R2n_compose.yml run --rm --no-deps --entrypoint /bin/bash driverLogic_service
```

终端内使用主逻辑的 `rgbd_test`。启动前确认 ROS 环境和 overlay 已载入，并核对 `ros2 pkg prefix vision_interfaces`。如果缺少该接口，先在主逻辑容器内编译 `src/vision_lib/vision_interfaces` 并 source 对应的 overlay。

```bash
export LOGIC_ROOT="$HOME/ros2_ws"
cd "$LOGIC_ROOT"
export RMW_IMPLEMENTATION=rmw_zenoh_cpp ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=1
export ZENOH_CONFIG_OVERRIDE=transport/shared_memory/enabled=false
export PYTHONPATH="$LOGIC_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
ros2 topic info /rgbd_side/candidates --verbose
python3 -m MainLogic.Main --main-module rgbd_test --main-func async_main
```

旧版主逻辑没有 `rgbd_test` 时，将交付包 `mainlogic/MainLogic/` 下的适配器和入口合入主逻辑 `src/MainLogic/`，再以 `--main-module rgbd_readonly` 启动。两个只读入口均复用主逻辑已初始化的 ROS 节点。联调时确认有效候选能到达、空帧立即清空、视觉断流后候选过期、恢复发布后重新收到结果。收不到消息时先核对两端 RMW、domain、router 和 ROS overlay。

## 4. 候选接口

`/rgbd_side/candidates` 发布 `vision_interfaces/msg/RgbdCandidateArray`，QoS 为可靠、易失、深度 1。视觉计算开关为 `/rgbd_side/set_enabled`（`std_srvs/srv/SetBool`），默认关闭（`start_enabled=false`）：开启时清空关闭期间的旧同步队列并重新等待新图对；关闭时停止 YOLO/深度/平面拟合、清空同步队列、使在途 worker 结果失效，并在存在活动候选时发布一次空候选与 `DELETEALL` marker。

适配器用 `snapshot()` 返回整帧快照，每次业务决策前重新读取；通过 `await adapter.enable()` / `await adapter.disable()`（或 `set_enabled(bool)`）控制视觉计算，`adapter.enabled` 返回已知开关状态。`RgbdSnapshot.status` 包含 7 种状态：`waiting / active / empty / stale / invalid / disabled / closed`，仅 `active` 返回非空 `candidates`。默认 0.5 秒的有效期按本地接收时钟计算，`age_s` 同样从本地接收时算起。

业务入口可参照 `rgbd_test`，为已经初始化的 `RosBridgeNodeInstance` 建一个 `RgbdAdapter`，供协程共享，退出时调用 `adapter.close()`。候选选择和坐标变换由业务层负责。

- `position_m` 为相机光学系中可见面的重心，单位米，X 向右、Y 向下、Z 向前。转换到机械臂基座前需通过手眼标定得到对应的 TF。
- `normal` 为朝向相机的单位法向，由消息位姿四元数的局部 +Z 计算。
- `class_id` 为 0（block）或 1（top）。`color_id` 为 0（未知）、1（红）、2（蓝）、3（红蓝混色）。
- `score` 为 YOLO 置信度。`stamp_ns` 和 `frame_id` 保留采集时间与坐标系。

采集和查看器的 YAML 在 `vision_lib/vision_depth/config/`，HSV 阈值在 `configs/color_thresholds.yaml`。修改 ROS 配置后重新编译并重启，修改 HSV 配置后重启识别。

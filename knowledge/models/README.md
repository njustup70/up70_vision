# 模型权重（不进版本库）

这个目录放**模型文件**，内容全部被 `.gitignore` 忽略（`*.onnx` / `*.pt`），
所以仓库里只有这份说明，克隆下来是空的。

## 当前模型（2026-12-07）

权重都不进 Git；换机器要单独拷 **`.onnx` + 同名 `.names.json`**，并记录 SHA-256。

| 模型 | 用途 | 说明 |
|---|---|---|
| `yolov8n_mix4.onnx` | RGB-D 侧面查看器默认 | 类别 `0=block`、`1=top`，640；**文件名是历史槽位名**，当前内容为 v9clean（2026-11-29 替换），接口经离线校验、真机效果待复核，不要假设与旧 mix4 等价 |
| `yolov8n_arm_top_obb.onnx` | **俯视机械臂默认（OBB）** | 单类 `0=top` 的旋转框权重，640；2026-12-07 用 01 标注素材（433 框）微调，val mAP50 0.995；检测器 `model_type: obb` |
| `yolov8n_v4.onnx` | **2D 当前最好** | 在 mix4 基础上加 g7 新场次；v3 test mAP50 0.905 / P0.937 / R0.825；接 RGB-D 前需和深度侧联调 |
| `yolov8n_v3_aug2.onnx` | 2D 回退 | 90° 增广版，mAP50 0.891 |
| `yolov8n_mix2.onnx` | 历史对照 | 只在复现旧结果时用 |

本机文件的 SHA-256（**这份清单是 hash 的唯一来源**，换版本时在这里更新；
`knowledge/docs/整机联调说明.md` 与 2D 联调说明都引用这里，不各自复述）：

```text
ca1cf4ca9b934290cc176f318b237a9c1eeb11b5fd79b98e4d4e2f687ff45911  yolov8n_mix4.onnx
81b473df621397bd67d4e2fe880dd0234d43cd42cc84443f4ddc873caee3621c  yolov8n_mix4.names.json
4f81ad4fea8da8277cdf6865c1fd486c9f0821d33e89a637c6691a6c41c29925  yolov8n_arm_top_obb.onnx
d7b9ccd20afd262ba3dd80dbe429d2d92f3ffd87d619aa1ea59be83d20c60bc1  yolov8n_arm_top_obb.names.json
fc3e423d32d307e91d626a079874302b499c6d15066cee62a81df3a1855a5410  yolov8n_v4.onnx
81b473df621397bd67d4e2fe880dd0234d43cd42cc84443f4ddc873caee3621c  yolov8n_v4.names.json
```

> **2026-11-29 权重替换**：侧视默认槽位 `yolov8n_mix4.onnx` 的内容已换成 v9clean，输出 `(1,6,8400)`、类名不变，hash 由 `f5f43f2…` 变为 `ca1cf4c…`。文件名未改：仓库与交付包内共 40 余处引用该槽位名，且 `vision/depth/docs/progress.md` 等历史记录里的 mix4 结论不应追改，因此替换事实只在本文件 hash 与交付包 `models/SHA256SUMS` 体现。旧 mix4 的真机验证结论不适用于新权重。

> 两个 `.names.json` 内容相同（都是 `0=block`、`1=top`），所以 hash 一样；但文件仍要成对拷贝。

`vision/yolo/detector.py` 只吃 ONNX；即使 RGB-D 由深度侧启动，也是复用同一个 `YoloDetector`。
换模型时要同时改 `detector.yolo.weights` 或 `ros2_ws/src/vision_depth/config/rgbd_side_viewer.yaml` 的 `weights`。类别名称和置信度不能证明单箱框、颜色或物理面的正确性。

> **镜像相关（2026-11-04）**：`.dockerignore` 已为默认模型与 480 降级版开了例外，`COPY knowledge/` 会把**构建机上有的**这两组权重带进镜像；构建机上没有模型时镜像照常构建成功，只是运行到 YOLO 会报 `FileNotFoundError`。所以部署时不要假设镜像自带模型，用 `-v <models>:/opt/vision/knowledge/models:ro` 挂载最稳。环境准备方式见 [YOLO 2D 与主逻辑联调说明](../docs/YOLO2D与主逻辑联调说明.md) 第 2 节。

## 需要什么

`vision/yolo/detector.py` 只认 **ONNX**（用 `cv2.dnn` 推理，容器里不需要 torch）：

```
knowledge/models/yolov8n.onnx        12.9 MB   模型本体
knowledge/models/yolov8n.names.json  类名表    导出时自动生成（容器里没有 onnx 包也能读）
```

## 怎么得到（在装了 ultralytics 的机器上，跑一次就够）

```bash
# 本机是 ~/.venvs/yolo（torch CPU 版 + ultralytics）
# 该 venv 需要能 import 本包：在里面 `pip install -e .`，或按下面这样带 PYTHONPATH
~/.venvs/yolo/bin/python lab/export_yolo.py --weights yolov8n.pt
```

输入 `.pt` 不存在时 ultralytics 会自动下载（约 6 MB）。导出脚本会把 ONNX 和类名
sidecar 一起写进本目录，并打印运行时该用的 `--set` 参数。

## 选别的模型

```bash
# 更准但更慢 / 更快但更粗
~/.venvs/yolo/bin/python lab/export_yolo.py --weights yolo11s.pt --imgsz 640
```

导出其他模型后，可把 `configs/default.yaml` 的 `detector.yolo.weights` 指过去。

## 实测参考（这台机器，纯 CPU）

| 输入 | 耗时 | 备注 |
|---|---|---|
| 640x640 直接前向 | 26 ms | `cv2.dnn` 纯推理 |
| 1280x1024 一帧（含 letterbox + NMS） | 26~35 ms | 容器 cv2 4.14 |

相机最高 25 fps（40 ms/帧预算），够用。

## ⚠️ 许可

YOLOv8 的**权重与代码是 AGPL-3.0**。队内自用没问题；如果要对外发布程序（比赛提交、
开源、交付给学校），AGPL 要求一并提供源码。正式交付前请跟队长确认，或换
Apache-2.0 / MIT 的模型（YOLOX、NanoDet 等，接口一样挂在这个目录下）。

## 预训练权重认什么

COCO 的 80 类（人、车、瓶子、杯子…）。**不认识我们的色块**——实测在 `data/calib`
的棋盘图上是 0 个框，属正常。要它认物块，得标注数据 + 微调（见 `knowledge/docs/progress.md` 的 M5）。

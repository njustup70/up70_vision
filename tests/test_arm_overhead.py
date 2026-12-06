"""D435i 俯视多帧融合、畸变对齐、塔顶上表面中心定位与地面摆放状况判别单测。"""

from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'ros2_ws/src/vision_depth'))

from vision.depth import Intrinsics
from vision.depth.arm_overhead import (
    OverheadParams,
    classify_overhead_scene,
    estimate_ground_plane,
    measure_overhead_top,
    merge_burst_detections,
    temporal_median_depth,
)
from vision.depth.rgbd import RgbdRectifier
from vision.yolo.color_check import judge_overhead_layout, parse_thresholds


def _make_intrinsics(w=320, h=240, fx=300.0, fy=300.0):
    return Intrinsics(fx=fx, fy=fy, cx=w / 2.0, cy=h / 2.0, width=w, height=h)


def _draw_overhead_cube_depth(depth_mm, intr: Intrinsics, center_xy_mm, size_mm, top_z_mm):
    """按物理尺寸向深度图写入一块正对俯视立方体的顶面区域，并返回像素框。"""
    cx_mm, cy_mm = center_xy_mm
    half = size_mm / 2.0
    x_min, x_max = cx_mm - half, cx_mm + half
    y_min, y_max = cy_mm - half, cy_mm + half
    u1 = max(0, int(round(intr.fx * x_min / top_z_mm + intr.cx)))
    u2 = min(intr.width, int(round(intr.fx * x_max / top_z_mm + intr.cx)))
    v1 = max(0, int(round(intr.fy * y_min / top_z_mm + intr.cy)))
    v2 = min(intr.height, int(round(intr.fy * y_max / top_z_mm + intr.cy)))
    depth_mm[v1:v2, u1:u2] = int(round(top_z_mm))
    return (u1, v1, u2, v2)


def test_rgbd_rectifier_handles_d435i_shared_distortion_and_orbbec_zero():
    """D435i 彩深共用非零畸变网格时走最近邻深度校正，且畸变不匹配时明确报错。"""
    rectifier = RgbdRectifier()
    h, w = 120, 160
    color = np.full((h, w, 3), 120, dtype=np.uint8)
    depth = np.full((h, w), 800, dtype=np.uint16)
    k = [150.0, 0.0, 80.0, 0.0, 150.0, 60.0, 0.0, 0.0, 1.0]

    # Case 1: D435i 共享非零 plumb_bob 畸变
    ci = {'width': w, 'height': h, 'frame_id': 'camera_color_optical_frame',
          'distortion_model': 'plumb_bob', 'k': k, 'd': [0.15, -0.1, 0.0, 0.0, 0.0]}
    di = dict(ci)
    rc, rd, valid, pk = rectifier.apply_pair(color, depth, ci, di)
    assert rc.shape == color.shape and rd.dtype == np.uint16
    assert valid[60, 80] and not valid[0, 0]
    assert set(np.unique(rd)).issubset({0, 800})
    assert pk == pytest.approx(k)

    # Case 2: Orbbec 零畸变深度 + 非零畸变彩色，深度图不经过重采样
    di_zero = dict(ci, d=[0.0] * 5)
    rc2, rd2, valid2, _ = rectifier.apply_pair(color, depth, ci, di_zero)
    assert rd2 is depth
    assert valid2[60, 80]

    # Case 3: 彩深各自带有不同非零畸变时必须拒绝
    di_mismatch = dict(ci, d=[0.05, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match='must match color'):
        rectifier.apply_pair(color, depth, ci, di_mismatch)


def test_temporal_median_depth_suppresses_noise_and_flying_pixels():
    """5 帧静止时间中值应消除单帧偶发飞点和 0 空洞，保留真实物理深度。"""
    base = np.full((60, 80), 900, dtype=np.uint16)
    rng = np.random.default_rng(42)
    frames = []
    for i in range(5):
        f = (base + rng.integers(-4, 5, size=base.shape)).astype(np.uint16)
        if i == 0:
            f[10:15, 10:15] = 2500  # 单帧飞点
        if i in (1, 2):
            f[20:25, 20:25] = 0     # 2/5 帧空洞仍满足 >=50% 有效
        if i in (0, 1, 2):
            f[40:45, 40:45] = 0     # 3/5 帧无效 -> 必须清零
        frames.append(f)

    med = temporal_median_depth(frames, min_valid_ratio=0.5)
    assert abs(float(med[12, 12]) - 900.0) <= 4.0
    assert abs(float(med[22, 22]) - 900.0) <= 5.0
    assert np.all(med[40:45, 40:45] == 0)


def test_merge_burst_detections_filters_transient_fp_and_stabilizes_boxes():
    """连拍共识框应滤除单帧误检，并对稳定目标取中位框。"""
    f0 = [{'bbox_xyxy': [10, 10, 50, 50], 'class_id': 1, 'class_name': 'top', 'score': 0.85},
          {'bbox_xyxy': [200, 10, 240, 50], 'class_id': 0, 'class_name': 'block', 'score': 0.55}]
    f1 = [{'bbox_xyxy': [12, 11, 52, 51], 'class_id': 1, 'class_name': 'top', 'score': 0.90}]
    f2 = [{'bbox_xyxy': [11, 10, 51, 50], 'class_id': 1, 'class_name': 'top', 'score': 0.88}]

    merged = merge_burst_detections([f0, f1, f2])
    assert len(merged) == 1
    assert merged[0]['bbox_xyxy'] == [11, 10, 51, 50]
    assert merged[0]['class_name'] == 'top'


def test_overhead_top_center_rejects_hole_and_edge_flying_pixels():
    """带内部空洞与外扩框边界飞点时，几何中心误差应远小于 5 mm。"""
    intr = _make_intrinsics()
    ground_z = 1600.0
    top_z = 1050.0  # 离地 550 mm
    depth = np.full((intr.height, intr.width), int(ground_z), dtype=np.uint16)
    box = _draw_overhead_cube_depth(depth, intr, (-140.0, -40.0), 200.0, top_z)
    # 在方块内部造一处偏向左上角的反光空洞，并用外扩 YOLO 框把背景地面与边界飞点框进来
    depth[box[1] + 5:box[1] + 22, box[0] + 5:box[0] + 22] = 0
    loose_box = (max(0, box[0] - 6), max(0, box[1] - 6),
                 min(intr.width, box[2] + 6), min(intr.height, box[3] + 6))

    params = OverheadParams()
    gp = estimate_ground_plane(depth, intr, [loose_box], params=params)
    assert gp is not None and gp.source == 'ransac'

    meas, mask = measure_overhead_top(depth, intr, loose_box, ground_plane=gp, params=params)
    assert meas['status'] == 'ok'
    assert meas['height_above_ground_mm'] == pytest.approx(550.0, abs=4.0)
    # 真值几何中心为 (-140, -40, 1050) mm；腐蚀 + 最小外接矩形不受内部偏心空洞影响
    err_xy = np.hypot(meas['center_mm'][0] - (-140.0), meas['center_mm'][1] - (-40.0))
    assert err_xy < 4.0
    assert abs(meas['center_mm'][2] - 1050.0) < 2.0
    assert np.count_nonzero(mask) > 0


def test_overhead_color_layouts_and_custom_mapping():
    """俯视判色应区分纯红/纯蓝及红蓝四向分割，并按用户自定义映射输出数字。"""
    thresholds = parse_thresholds({
        'red': [[0, 120, 70, 10, 255, 255], [170, 120, 70, 179, 255, 255]],
        'blue': [[105, 65, 40, 135, 255, 255]],
    })
    img = np.zeros((100, 100, 3), dtype=np.uint8)

    # 左红右蓝
    img[:, :50] = (0, 0, 230)
    img[:, 50:] = (230, 0, 0)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    assert judge_overhead_layout(hsv, (0, 0, 100, 100), thresholds).layout == 'split_red_left'

    # 左蓝右红
    img[:, :50] = (230, 0, 0)
    img[:, 50:] = (0, 0, 230)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    assert judge_overhead_layout(hsv, (0, 0, 100, 100), thresholds).layout == 'split_blue_left'

    # 上红下蓝
    img[:50, :] = (0, 0, 230)
    img[50:, :] = (230, 0, 0)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    assert judge_overhead_layout(hsv, (0, 0, 100, 100), thresholds).layout == 'split_red_up'

    # 上蓝下红 + 掩码剔除底色干扰
    img[:] = (0, 230, 0)  # 绿色背景
    img[20:50, 20:80] = (230, 0, 0)
    img[50:80, 20:80] = (0, 0, 230)
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:80, 20:80] = 255
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    assert judge_overhead_layout(hsv, (0, 0, 100, 100), thresholds, mask=mask).layout == 'split_blue_up'


def test_classify_overhead_scene_four_targets_and_partial_visibility():
    """支持四目标同帧、仅见塔顶、仅见地面物块以及用户自定义状态数字编码。"""
    custom_map = {
        'absent': 99,
        'unknown': 0,
        'top_red_only': 11,
        'top_blue_only': 12,
        'top_split_red_left': 13,
        'top_split_blue_left': 14,
        'top_split_red_up': 15,
        'top_split_blue_up': 16,
        'block_red': 21,
        'block_blue': 22,
    }
    objs = [
        {'status': 'ok', 'center_mm': [220.0, -150.0, 1000.0], 'normal': [0, 0, -1],
         'height_above_ground_mm': 550.0, 'extent_mm': [198.0, 195.0],
         'class_name': 'top', 'score': 0.91, 'color_layout': 'split_red_left'},
        {'status': 'ok', 'center_mm': [-210.0, -140.0, 1000.0], 'normal': [0, 0, -1],
         'height_above_ground_mm': 550.0, 'extent_mm': [199.0, 197.0],
         'class_name': 'top', 'score': 0.94, 'color_layout': 'red_only'},
        {'status': 'ok', 'center_mm': [-180.0, 180.0, 1350.0], 'normal': [0, 0, -1],
         'height_above_ground_mm': 200.0, 'extent_mm': [198.0, 196.0],
         'class_name': 'block', 'score': 0.80, 'color_layout': 'red_only'},  # YOLO误标成block，应靠200mm尺寸纠回top
        {'status': 'ok', 'center_mm': [200.0, 190.0, 1200.0], 'normal': [0, 0, -1],
         'height_above_ground_mm': 350.0, 'extent_mm': [346.0, 344.0],
         'class_name': 'block', 'score': 0.92, 'color_layout': 'blue_only'},
    ]
    scene = classify_overhead_scene(objs, ground_state_mapping=custom_map, has_ground_plane=True)
    assert scene['left_top']['valid'] and scene['right_top']['valid']
    assert scene['left_top']['center_m'] == pytest.approx([-0.21, -0.14, 1.0])
    assert scene['right_top']['center_m'] == pytest.approx([0.22, -0.15, 1.0])
    assert scene['left_block']['state'] == 11 and scene['left_block']['physical_class'] == 'top'
    assert scene['right_block']['state'] == 22 and scene['right_block']['physical_class'] == 'block'

    # 仅出现右侧单个地面物块时，左右塔顶无效、左侧地面按 absent 编码
    partial = classify_overhead_scene([objs[3]], ground_state_mapping=custom_map, has_ground_plane=True)
    assert not partial['left_top']['valid'] and not partial['right_top']['valid']
    assert partial['left_block']['state'] == 99
    assert partial['right_block']['state'] == 22

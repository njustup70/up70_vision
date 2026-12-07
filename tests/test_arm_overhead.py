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


def test_containment_suppression_keeps_single_enclosing_box():
    """大框(block)套正面/局部小框(top)时应触发包含度抑制只出 1 框，且不吞掉强小目标。"""
    big_block = {'bbox_xyxy': [80, 60, 220, 200], 'class_id': 0, 'class_name': 'block', 'score': 0.78}
    inner_front_top = {'bbox_xyxy': [95, 135, 205, 195], 'class_id': 1, 'class_name': 'top', 'score': 0.62}
    higher_inner_top = {'bbox_xyxy': [95, 135, 205, 195], 'class_id': 1, 'class_name': 'top', 'score': 0.85}

    # 单帧与连拍模式均应把嵌套子框抑制掉，保留包住完整物体的大框
    single = merge_burst_detections([[big_block, inner_front_top]])
    assert len(single) == 1
    assert single[0]['bbox_xyxy'] == [80, 60, 220, 200]

    burst = merge_burst_detections([
        [big_block, higher_inner_top],
        [big_block, higher_inner_top],
        [big_block, higher_inner_top],
    ])
    assert len(burst) == 1
    assert burst[0]['bbox_xyxy'] == [80, 60, 220, 200]

    # 弱大背景误框（面积远大于4倍且分差>0.2）不能吞掉高分紧致目标
    giant_weak = {'bbox_xyxy': [10, 10, 310, 230], 'class_id': 0, 'class_name': 'block', 'score': 0.56}
    tight_strong = {'bbox_xyxy': [100, 80, 160, 140], 'class_id': 1, 'class_name': 'top', 'score': 0.92}
    kept = merge_burst_detections([[giant_weak, tight_strong]])
    assert len(kept) == 1
    assert kept[0]['bbox_xyxy'] == [100, 80, 160, 140]


def test_multi_plane_peeling_separates_top_from_steep_front_face():
    """单框同时包含水平顶面与大面积竖直/斜切正面时，有/无地面兜底均应只选水平顶面并拒绝对竖直面误拟合。"""
    intr = _make_intrinsics(w=320, h=240, fx=300.0, fy=300.0)
    ground_z = 1600.0
    top_z = 1000.0
    depth = np.full((intr.height, intr.width), int(ground_z), dtype=np.uint16)

    # 顶部水平面：200x200 mm -> u=[145..205], v=[45..105]（3600 px）
    top_box = _draw_overhead_cube_depth(depth, intr, (45.0, -150.0), 200.0, top_z)
    # 在同一物体下方紧挨着造一个大面积斜切正面（v=[105..195], 倾斜 ~60°，5400 px，比顶面更大！）
    u1, _, u2, v2 = top_box
    front_v2 = 195
    for v in range(v2, front_v2):
        frac = (v - v2) / float(front_v2 - v2)
        z_val = int(round(top_z + 15.0 + frac * 520.0))
        depth[v, u1:u2] = z_val

    combined_box = (u1 - 5, top_box[1] - 5, u2 + 5, front_v2 + 5)
    params = OverheadParams()

    # Case 1: 有地面平面
    gp = estimate_ground_plane(depth, intr, [combined_box], params=params)
    assert gp is not None and gp.source == 'ransac'
    meas_g, _ = measure_overhead_top(depth, intr, combined_box, ground_plane=gp, params=params)
    assert meas_g['status'] == 'ok'
    assert meas_g['tilt_deg'] < 5.0
    assert np.hypot(meas_g['center_mm'][0] - 45.0, meas_g['center_mm'][1] - (-150.0)) < 5.0
    assert abs(meas_g['center_mm'][2] - top_z) < 5.0

    # Case 2: 无地面平面（ground_plane=None，框内同时露出顶面、斜切正面与背景地面）
    meas_ng, _ = measure_overhead_top(depth, intr, combined_box, ground_plane=None, params=params)
    assert meas_ng['status'] == 'ok'
    assert meas_ng['tilt_deg'] < 5.0
    assert np.hypot(meas_ng['center_mm'][0] - 45.0, meas_ng['center_mm'][1] - (-150.0)) < 5.0
    assert abs(meas_ng['center_mm'][2] - top_z) < 5.0

    # Case 3: 只框住竖直/大倾角正面时，必须被 max_top_tilt_deg=18° 明确拒绝
    front_only_box = (u1, v2 + 4, u2, front_v2)
    meas_front, _ = measure_overhead_top(depth, intr, front_only_box, ground_plane=gp, params=params)
    assert meas_front['status'] == 'no_plane'
    assert 'excessive_top_tilt' in meas_front['reason']


def test_ambiguous_same_height_planes_rejected():
    """同一框内出现两个相近高度的冲突水平面时，应返回 no_plane(ambiguous_planes)。"""
    intr = _make_intrinsics()
    depth = np.full((intr.height, intr.width), 1600, dtype=np.uint16)
    b1 = _draw_overhead_cube_depth(depth, intr, (-115.0, 0.0), 180.0, 1000.0)
    b2 = _draw_overhead_cube_depth(depth, intr, (115.0, 0.0), 180.0, 1020.0)
    merged_box = (b1[0] - 4, min(b1[1], b2[1]) - 4, b2[2] + 4, max(b1[3], b2[3]) + 4)
    params = OverheadParams()
    gp = estimate_ground_plane(depth, intr, [merged_box], params=params)
    meas, _ = measure_overhead_top(depth, intr, merged_box, ground_plane=gp, params=params)
    assert meas['status'] == 'no_plane'
    assert meas['reason'] == 'ambiguous_planes'


def test_center_gates_reject_narrow_strip_hole_and_border_clip():
    """验证三重门控：过窄条带、中心大空洞、缺角低填充与图像边界/黑带裁剪均被拦截。"""
    intr = _make_intrinsics()
    params = OverheadParams()

    # 1. 过窄棱边条带（~50mm 宽） -> invalid_extent
    depth = np.full((intr.height, intr.width), 1600, dtype=np.uint16)
    depth[80:140, 130:146] = 1050  # 16 px * 1050/300 = 56 mm
    gp = estimate_ground_plane(depth, intr, [(126, 76, 150, 144)], params=params)
    m_strip, _ = measure_overhead_top(depth, intr, (126, 76, 150, 144), ground_plane=gp, params=params)
    assert m_strip['status'] == 'no_plane'
    assert m_strip['reason'] == 'invalid_extent'

    # 2. 中心存在大反光空洞（吸盘接触半径 25mm 内无支撑） -> insufficient_center_support
    depth = np.full((intr.height, intr.width), 1600, dtype=np.uint16)
    box = _draw_overhead_cube_depth(depth, intr, (0.0, 0.0), 220.0, 1050.0)
    cx_px, cy_px = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
    depth[cy_px - 10:cy_px + 10, cx_px - 10:cx_px + 10] = 0
    gp = estimate_ground_plane(depth, intr, [box], params=params)
    m_hole, _ = measure_overhead_top(depth, intr, box, ground_plane=gp, params=params)
    assert m_hole['status'] == 'no_plane'
    assert m_hole['reason'] == 'insufficient_center_support'

    # 3. 缺掉一大角（L 形/三角缺损，fill_ratio 过低） -> low_fill_ratio
    depth = np.full((intr.height, intr.width), 1600, dtype=np.uint16)
    box = _draw_overhead_cube_depth(depth, intr, (0.0, 0.0), 220.0, 1050.0)
    depth[box[1]:(box[1] + box[3]) // 2 + 8, (box[0] + box[2]) // 2 - 8:box[2]] = 1600
    gp = estimate_ground_plane(depth, intr, [box], params=params)
    m_fill, _ = measure_overhead_top(depth, intr, box, ground_plane=gp, params=params)
    assert m_fill['status'] == 'no_plane'
    assert m_fill['reason'] == 'low_fill_ratio'

    # 4. 紧贴双目左缘盲区黑带（depth[:, :50] == 0） -> clipped_by_border
    depth = np.full((intr.height, intr.width), 1600, dtype=np.uint16)
    box = _draw_overhead_cube_depth(depth, intr, (-350.0, 0.0), 220.0, 1050.0)
    depth[:, :45] = 0
    gp = estimate_ground_plane(depth, intr, [box], params=params)
    m_clip, _ = measure_overhead_top(depth, intr, box, ground_plane=gp, params=params)
    assert m_clip['status'] == 'no_plane'
    assert m_clip['reason'] == 'clipped_by_border'


def test_nominal_ground_normal_and_workspace_depth_cap():
    """支持带倾角标称地面兜底，且无地面时过滤 > max_object_z_mm 的远景杂物。"""
    intr = _make_intrinsics()
    # 全场背景置 0 使 RANSAC 失效，走标称平面兜底
    depth = np.zeros((intr.height, intr.width), dtype=np.uint16)
    box = _draw_overhead_cube_depth(depth, intr, (0.0, 0.0), 200.0, 1050.0)
    params = OverheadParams(
        nominal_ground_z_mm=1600.0,
        nominal_ground_normal=(0.0, -0.1, -0.9949874),
    )
    gp = estimate_ground_plane(depth, intr, [box], params=params)
    assert gp is not None and gp.source == 'nominal'
    assert gp.normal[2] < 0

    # 无地面时超过 max_object_z_mm(2000mm) 的远背景框应被拦截，不能拉偏 z_mid
    far_depth = np.full((intr.height, intr.width), 2300, dtype=np.uint16)
    far_box = _draw_overhead_cube_depth(far_depth, intr, (0.0, 0.0), 200.0, 2250.0)
    m_far, _ = measure_overhead_top(far_depth, intr, far_box, ground_plane=None, params=OverheadParams())
    assert m_far['status'] == 'no_plane'
    assert m_far['reason'] == 'beyond_max_object_z'

    scene = classify_overhead_scene(
        [
            {'status': 'ok', 'center_mm': [150.0, 0.0, 1400.0], 'normal': [0, 0, -1],
             'height_above_ground_mm': None, 'extent_mm': [345.0, 344.0],
             'class_name': 'block', 'score': 0.90, 'color_layout': 'red_only'},
            {'status': 'ok', 'center_mm': [-200.0, 0.0, 2300.0], 'normal': [0, 0, -1],
             'height_above_ground_mm': None, 'extent_mm': [200.0, 200.0],
             'class_name': 'top', 'score': 0.70, 'color_layout': 'blue_only'},
        ],
        has_ground_plane=False,
    )
    assert scene['right_block']['valid'] is True
    assert scene['left_top']['valid'] is False


def test_scene_3d_dedup_and_strict_left_right_split():
    """同 XY 位置不重占 R_TOP/R_BLK；同侧双正 X 不得强拆成 L_TOP + R_TOP。"""
    # 1. 同一物理位置（XY 间距 ~17mm < 130mm）出现两个候选 -> 只保留更优的 1 个
    dup_objs = [
        {'status': 'ok', 'center_mm': [115.0, 25.0, 1050.0], 'normal': [0, 0, -1],
         'height_above_ground_mm': 550.0, 'extent_mm': [200.0, 198.0],
         'fill_ratio': 0.96, 'tilt_deg': 2.0, 'inlier_count': 2400,
         'class_name': 'top', 'score': 0.88, 'color_layout': 'red_only'},
        {'status': 'ok', 'center_mm': [111.0, 9.0, 1280.0], 'normal': [0, 0, -1],
         'height_above_ground_mm': 320.0, 'extent_mm': [190.0, 175.0],
         'fill_ratio': 0.80, 'tilt_deg': 12.0, 'inlier_count': 900,
         'class_name': 'block', 'score': 0.78, 'color_layout': 'split_red_left'},
    ]
    scene_dup = classify_overhead_scene(dup_objs, has_ground_plane=True)
    assert scene_dup['right_top']['valid'] is True
    assert scene_dup['right_block']['valid'] is False
    assert scene_dup['decisions'][1]['rejected_reason'] == 'dedup_3d_xy'

    # 2. 右侧出现两个正 X 塔顶候选 -> left_top 严格 invalid，right_top 取最佳 1 个
    same_side_objs = [
        {'status': 'ok', 'center_mm': [120.0, -30.0, 1050.0], 'normal': [0, 0, -1],
         'height_above_ground_mm': 550.0, 'extent_mm': [200.0, 198.0],
         'class_name': 'top', 'score': 0.91, 'color_layout': 'red_only'},
        {'status': 'ok', 'center_mm': [320.0, 20.0, 1040.0], 'normal': [0, 0, -1],
         'height_above_ground_mm': 560.0, 'extent_mm': [202.0, 199.0],
         'class_name': 'top', 'score': 0.72, 'color_layout': 'blue_only'},
    ]
    scene_side = classify_overhead_scene(same_side_objs, has_ground_plane=True)
    assert scene_side['left_top']['valid'] is False
    assert scene_side['right_top']['valid'] is True
    assert scene_side['right_top']['center_m'] == pytest.approx([0.12, -0.03, 1.05])
    assert scene_side['decisions'][0]['assigned_slot'] == 'right_top'
    assert scene_side['decisions'][1]['rejected_reason'] == 'same_side_conflict'


def test_load_arm_config_and_pipeline_role_writeback():
    """验证 configs/arm_vision.yaml 新参数加载及 ArmPipeline 渲染角色回写。"""
    from types import SimpleNamespace as NS
    from vision_depth.arm_pipeline import ArmPipeline, load_arm_config, render_arm_result
    from vision.types import Detection

    mapping, params, thresholds, color_cfg, layout_cfg = load_arm_config(ROOT / 'configs/arm_vision.yaml')
    assert params.max_top_tilt_deg == pytest.approx(18.0)
    assert params.max_object_z_mm == pytest.approx(2000.0)
    assert params.dedup_xy_mm == pytest.approx(130.0)
    assert params.min_top_extent_mm == pytest.approx(120.0)
    assert params.max_top_extent_mm == pytest.approx(430.0)

    w, h = 320, 240
    color = np.full((h, w, 3), 120, dtype=np.uint8)
    depth = np.full((h, w), 1600, dtype=np.uint16)
    depth[40:100, 180:240] = 1050
    color[40:100, 180:240] = (0, 0, 220)

    class StubDet:
        def detect(self, _img):
            return [
                Detection((180, 40, 240, 100), 'block', 0, 0.85),
                Detection((186, 60, 234, 96), 'top', 1, 0.65),
            ]

    ci = {'width': w, 'height': h, 'frame_id': 'camera_color_optical_frame',
          'distortion_model': 'plumb_bob', 'k': [300.0, 0.0, 160.0, 0.0, 300.0, 120.0, 0.0, 0.0, 1.0],
          'd': [0.0] * 5}
    pair = NS(
        color=NS(stamp_ns=10_000_000_000, payload=NS(
            width=w, height=h, step=w * 3, encoding='bgr8', is_bigendian=False, data=color.tobytes(),
            header=NS(frame_id='camera_color_optical_frame'),
        )),
        depth=NS(stamp_ns=10_000_000_000, payload=NS(
            width=w, height=h, step=w * 2, encoding='16UC1', is_bigendian=False, data=depth.tobytes(),
            header=NS(frame_id='camera_color_optical_frame'),
        )),
        epoch=1, received=1.0,
    )
    pipe = ArmPipeline(StubDet(), params=params, thresholds=thresholds, color_cfg=color_cfg,
                       ground_state_mapping=mapping, layout_cfg=layout_cfg)
    res = pipe({'pairs': [pair], 'ci': ci, 'di': dict(ci)})
    assert len(res['objects']) == 1
    assert res['objects'][0]['role'] == 'tower_top'
    assert res['objects'][0]['assigned_slot'] == 'right_top'
    canvas = render_arm_result(res, {'color_fps': 30.0, 'depth_fps': 30.0})
    assert canvas.shape[0] >= h

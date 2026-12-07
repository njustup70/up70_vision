"""D435i 俯视多帧融合、畸变对齐、塔顶上表面中心定位与地面摆放状况判别单测。"""

import math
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
    build_inner_square_mask,
    classify_overhead_scene,
    estimate_ground_plane,
    evaluate_suction_clearance,
    fit_fixed_square_2d,
    fold_square_yaw,
    measure_overhead_top,
    merge_burst_detections,
    project_plane_square_px,
    propose_depth_candidates,
    resolve_directed_yaw,
    temporal_median_depth,
    wrap_angle_pi,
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


def test_classify_overhead_scene_targets_sorting_and_yaw():
    """验证精简吸盘目标列表、自定义状态映射、高度过滤与双偏航角输出。"""
    custom_map = {
        'unknown': 0,
        'top_red': 11,
        'top_blue': 12,
        'top_split': 13,
        'block_red': 21,
        'block_blue': 22,
    }
    objs = [
        # 右侧红蓝对半 200mm（蓝->红在 +112° 方向，几何角 +20° -> 应吸附到 +110°）
        {'status': 'ok', 'center_mm': [200.0, 120.0, 1400.0], 'yaw_rad': np.radians(20.0),
         'height_above_ground_mm': 200.0, 'extent_mm': [198.0, 195.0], 'nominal_size_mm': 200.0,
         'graspable': True, 'class_name': 'top', 'score': 0.91,
         'color_layout': 'split_blue_up', 'color_angle_deg': 112.0},
        # 左侧 200mm 纯红（YOLO 误标为 block，应靠尺寸纠回 top_red，且 yaw 保持 [-pi/4, pi/4)）
        {'status': 'ok', 'center_mm': [-180.0, 180.0, 1400.0], 'yaw_rad': np.radians(-18.0),
         'height_above_ground_mm': 200.0, 'extent_mm': [198.0, 196.0], 'nominal_size_mm': 200.0,
         'graspable': True, 'class_name': 'block', 'score': 0.80,
         'color_layout': 'red_only', 'color_angle_deg': None},
        # 高处塔顶（550mm > max_ground_height_mm=450mm），在地面模式应被过滤
        {'status': 'ok', 'center_mm': [-210.0, -140.0, 1050.0], 'yaw_rad': 0.0,
         'height_above_ground_mm': 550.0, 'extent_mm': [199.0, 197.0], 'nominal_size_mm': 200.0,
         'graspable': True, 'class_name': 'top', 'score': 0.94, 'color_layout': 'red_only'},
        # 不可吸 350mm 蓝块（即便 x 在最左，graspable=False 也应排到可吸目标之后）
        {'status': 'ok', 'center_mm': [-320.0, 190.0, 1250.0], 'yaw_rad': np.radians(12.0),
         'height_above_ground_mm': 350.0, 'extent_mm': [346.0, 344.0], 'nominal_size_mm': 350.0,
         'graspable': False, 'class_name': 'block', 'score': 0.92, 'color_layout': 'blue_only'},
    ]
    scene = classify_overhead_scene(objs, ground_state_mapping=custom_map, has_ground_plane=True)
    targets = scene['targets']
    assert len(targets) == 3
    assert scene['decisions'][2]['rejected_reason'] == 'above_max_ground_height'
    # 排序：graspable=True 先按 X 从左到右 (-0.18 -> +0.20)，graspable=False 殿后 (-0.32)
    assert [t['state'] for t in targets] == [11, 13, 22]
    assert targets[0]['center_m'] == pytest.approx([-0.18, 0.18, 1.4])
    assert np.degrees(targets[0]['yaw_rad']) == pytest.approx(-18.0, abs=1e-4)
    assert np.degrees(targets[1]['yaw_rad']) == pytest.approx(110.0, abs=1e-4)
    assert targets[2]['graspable'] is False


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
            {'status': 'ok', 'center_mm': [150.0, 0.0, 1400.0], 'yaw_rad': 0.1,
             'height_above_ground_mm': None, 'extent_mm': [345.0, 344.0],
             'class_name': 'block', 'score': 0.90, 'color_layout': 'red_only'},
            {'status': 'ok', 'center_mm': [-200.0, 0.0, 2300.0], 'yaw_rad': 0.0,
             'height_above_ground_mm': None, 'extent_mm': [200.0, 200.0],
             'class_name': 'top', 'score': 0.70, 'color_layout': 'blue_only'},
        ],
        has_ground_plane=False,
    )
    assert len(scene['targets']) == 1
    assert scene['targets'][0]['center_m'] == pytest.approx([0.15, 0.0, 1.4])
    assert scene['decisions'][1]['rejected_reason'] == 'beyond_max_object_z'


def test_scene_3d_dedup_and_multi_target_retention():
    """同 XY 位置 3D 去重不重复输出；同侧多个不同物块全部保留并按 X 从左到右排列。"""
    dup_objs = [
        {'status': 'ok', 'center_mm': [115.0, 25.0, 1250.0], 'yaw_rad': 0.0,
         'height_above_ground_mm': 350.0, 'extent_mm': [348.0, 346.0],
         'fill_ratio': 0.96, 'tilt_deg': 2.0, 'inlier_count': 2400,
         'class_name': 'block', 'score': 0.88, 'color_layout': 'red_only'},
        {'status': 'ok', 'center_mm': [111.0, 9.0, 1380.0], 'yaw_rad': 0.0,
         'height_above_ground_mm': 220.0, 'extent_mm': [190.0, 175.0],
         'fill_ratio': 0.80, 'tilt_deg': 12.0, 'inlier_count': 900,
         'class_name': 'top', 'score': 0.78, 'color_layout': 'split_red_left'},
    ]
    scene_dup = classify_overhead_scene(dup_objs, has_ground_plane=True)
    assert len(scene_dup['targets']) == 1
    assert scene_dup['targets'][0]['state'] == 4  # block_red
    assert scene_dup['decisions'][1]['rejected_reason'] == 'dedup_3d_xy'

    # 右侧同侧两个不同物块应均保留，且按 X 升序排列
    same_side_objs = [
        {'status': 'ok', 'center_mm': [320.0, 20.0, 1400.0], 'yaw_rad': 0.2,
         'height_above_ground_mm': 200.0, 'extent_mm': [202.0, 199.0],
         'class_name': 'top', 'score': 0.72, 'color_layout': 'blue_only'},
        {'status': 'ok', 'center_mm': [120.0, -30.0, 1400.0], 'yaw_rad': -0.1,
         'height_above_ground_mm': 200.0, 'extent_mm': [200.0, 198.0],
         'class_name': 'top', 'score': 0.91, 'color_layout': 'red_only'},
    ]
    scene_side = classify_overhead_scene(same_side_objs, has_ground_plane=True)
    assert len(scene_side['targets']) == 2
    assert scene_side['targets'][0]['center_m'] == pytest.approx([0.12, -0.03, 1.4])
    assert scene_side['targets'][1]['center_m'] == pytest.approx([0.32, 0.02, 1.4])


def test_load_arm_config_and_pipeline_role_writeback():
    """验证 configs/arm_vision.yaml 新参数加载及 ArmPipeline 偏航角与渲染回写。"""
    from types import SimpleNamespace as NS
    from vision_depth.arm_pipeline import ArmPipeline, load_arm_config, render_arm_result
    from vision.types import Detection

    mapping, params, thresholds, color_cfg, layout_cfg = load_arm_config(ROOT / 'configs/arm_vision.yaml')
    assert params.proposal_mode == 'yolo_roi'
    assert params.use_fixed_square_fit is True
    assert params.max_top_tilt_deg == pytest.approx(18.0)
    assert params.max_object_z_mm == pytest.approx(2000.0)
    assert params.dedup_xy_mm == pytest.approx(130.0)

    w, h = 320, 240
    color = np.full((h, w, 3), 120, dtype=np.uint8)
    depth = np.full((h, w), 1000, dtype=np.uint16)
    intr = Intrinsics(fx=300.0, fy=300.0, cx=160.0, cy=120.0, width=w, height=h)
    box = _draw_rotated_cube_scene(depth, color, intr, (90.0, -30.0), 200.0, 800.0, 15.0, split_color=True)

    class StubDet:
        def detect(self, _img):
            return [
                Detection(box, 'block', 0, 0.85),
                Detection((box[0] + 6, box[1] + 6, box[2] - 6, box[3] - 6), 'top', 1, 0.65),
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
    assert res['objects'][0]['role'] == 'ground_target'
    assert res['objects'][0]['assigned_slot'] == 'target_0'
    targets = res['scene']['targets']
    assert len(targets) == 1
    assert targets[0]['state'] == 3
    assert np.degrees(targets[0]['yaw_rad']) == pytest.approx(15.0, abs=2.5)
    canvas = render_arm_result(res, {'color_fps': 30.0, 'depth_fps': 30.0})
    assert canvas.shape[0] >= h


def _draw_rotated_cube_scene(depth_mm, color_bgr, intr: Intrinsics, center_xy_mm,
                             size_mm, top_z_mm, yaw_deg: float, split_color: bool = False):
    """按物理尺寸与真实偏航角绘制旋转顶面深度与可选红蓝对半彩图（yaw=0 时红在 +u、蓝在 -u）。"""
    cx, cy = float(center_xy_mm[0]), float(center_xy_mm[1])
    half = 0.5 * float(size_mm)
    rad = np.radians(float(yaw_deg))
    c, s = float(np.cos(rad)), float(np.sin(rad))

    def _to_px(local_pts):
        rx = cx + local_pts[:, 0] * c - local_pts[:, 1] * s
        ry = cy + local_pts[:, 0] * s + local_pts[:, 1] * c
        u = np.round(intr.fx * rx / top_z_mm + intr.cx).astype(np.int32)
        v = np.round(intr.fy * ry / top_z_mm + intr.cy).astype(np.int32)
        return np.column_stack((u, v)).reshape((-1, 1, 2))

    full_poly = _to_px(np.array([[-half, -half], [half, -half], [half, half], [-half, half]], dtype=np.float64))
    mask = np.zeros((intr.height, intr.width), dtype=np.uint8)
    cv2.fillPoly(mask, [full_poly], 255)
    depth_mm[mask > 0] = int(round(top_z_mm))

    if color_bgr is not None:
        if split_color:
            blue_poly = _to_px(np.array([[-half, -half], [0.0, -half], [0.0, half], [-half, half]], dtype=np.float64))
            red_poly = _to_px(np.array([[0.0, -half], [half, -half], [half, half], [0.0, half]], dtype=np.float64))
            cv2.fillPoly(color_bgr, [blue_poly], (220, 0, 0))
            cv2.fillPoly(color_bgr, [red_poly], (0, 0, 220))
        else:
            cv2.fillPoly(color_bgr, [full_poly], (0, 0, 220))

    ys, xs = np.nonzero(mask > 0)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def test_fixed_square_fit_yaw_precision_and_occlusion_recovery():
    """验证 3D 固定正方形 L-Shape 偏航角、单边遮挡中心恢复、异形杂物拒绝及内缩掩码。"""
    assert fold_square_yaw(np.radians(45.0)) == pytest.approx(-np.pi / 4.0, abs=1e-6)
    assert fold_square_yaw(np.radians(60.0)) == pytest.approx(np.radians(-30.0), abs=1e-6)
    assert fold_square_yaw(np.radians(-70.0)) == pytest.approx(np.radians(20.0), abs=1e-6)
    assert wrap_angle_pi(np.radians(180.0)) == pytest.approx(-np.pi, abs=1e-6)
    # 色偏 22° 时仍应精准吸附到几何边角 +15°
    assert np.degrees(resolve_directed_yaw(np.radians(15.0), 37.0)) == pytest.approx(15.0, abs=1e-6)
    assert np.degrees(resolve_directed_yaw(np.radians(-15.0), -110.0)) == pytest.approx(-105.0, abs=1e-6)

    intr = Intrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480)
    rng = np.random.default_rng(7)
    params = OverheadParams(nominal_ground_z_mm=650.0)

    for yaw_deg in (0.0, 20.0, 45.0, -30.0):
        depth = np.full((intr.height, intr.width), 650, dtype=np.uint16)
        box = _draw_rotated_cube_scene(depth, None, intr, (85.0, -40.0), 200.0, 450.0, yaw_deg)
        noise = rng.integers(-2, 3, size=depth.shape)
        depth = np.clip(depth.astype(np.int32) + noise, 1, 65534).astype(np.uint16)
        loose = (max(0, box[0] - 8), max(0, box[1] - 8), min(intr.width, box[2] + 8), min(intr.height, box[3] + 8))

        gp = estimate_ground_plane(depth, intr, [loose], params=params)
        meas, mask = measure_overhead_top(depth, intr, loose, ground_plane=gp, params=params)
        assert meas['status'] == 'ok'
        assert meas['nominal_size_mm'] == pytest.approx(200.0)
        assert -np.pi / 4.0 <= meas['yaw_rad'] < np.pi / 4.0
        err_xy = float(np.hypot(meas['center_mm'][0] - 85.0, meas['center_mm'][1] - (-40.0)))
        assert err_xy <= 3.0, f'yaw={yaw_deg}: err_xy={err_xy:.2f} mm'
        expected = fold_square_yaw(np.radians(yaw_deg))
        assert np.degrees(abs(fold_square_yaw(meas['yaw_rad'] - expected))) <= 2.0

        inner = build_inner_square_mask(
            mask, intr, meas['center_mm'], meas['normal'],
            meas['plane_axes'], meas['yaw_rad'], meas['nominal_size_mm'], inner_scale=0.70,
        )
        assert 0.35 <= np.count_nonzero(inner) / float(np.count_nonzero(mask)) <= 0.65

    # 单边 20 mm 深度遮挡：固定边长锚定对侧完整边，中心误差 <= 3 mm
    depth_occ = np.full((intr.height, intr.width), 650, dtype=np.uint16)
    box_occ = _draw_rotated_cube_scene(depth_occ, None, intr, (0.0, 0.0), 200.0, 450.0, 0.0)
    cut_px = int(round(20.0 * intr.fx / 450.0))
    depth_occ[box_occ[1]:box_occ[3], box_occ[2] - cut_px:box_occ[2] + 4] = 0
    gp_occ = estimate_ground_plane(depth_occ, intr, [box_occ], params=params)
    meas_occ, _ = measure_overhead_top(depth_occ, intr, box_occ, ground_plane=gp_occ, params=params)
    assert meas_occ['status'] == 'ok'
    assert float(np.hypot(meas_occ['center_mm'][0], meas_occ['center_mm'][1])) <= 3.0

    # 270 mm 非标杂物应触发 high_square_fit_residual
    depth_bad = np.full((intr.height, intr.width), 800, dtype=np.uint16)
    box_bad = _draw_rotated_cube_scene(depth_bad, None, intr, (0.0, 0.0), 270.0, 450.0, 0.0)
    gp_bad = estimate_ground_plane(depth_bad, intr, [box_bad], params=OverheadParams(nominal_ground_z_mm=800.0))
    meas_bad, _ = measure_overhead_top(depth_bad, intr, box_bad, ground_plane=gp_bad, params=OverheadParams())
    assert meas_bad['status'] == 'no_plane'
    assert meas_bad['reason'] == 'high_square_fit_residual'


def test_split_top_360_directed_yaw_across_all_quadrants():
    """验证 200 mm 半红半蓝塔顶在任意角度（含 45° 对角线与 180°）均可还原 [-pi, pi) 有向角。"""
    thresholds = parse_thresholds({
        'red': [[0, 120, 70, 10, 255, 255], [170, 120, 70, 179, 255, 255]],
        'blue': [[105, 65, 40, 135, 255, 255]],
    })
    intr = Intrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480)
    params = OverheadParams(nominal_ground_z_mm=650.0)

    for true_yaw_deg in (0.0, 45.0, 115.0, -75.0, -135.0, 180.0):
        depth = np.full((intr.height, intr.width), 650, dtype=np.uint16)
        color = np.full((intr.height, intr.width, 3), 80, dtype=np.uint8)
        box = _draw_rotated_cube_scene(depth, color, intr, (15.0, -10.0), 200.0, 450.0, true_yaw_deg, split_color=True)
        loose = (max(0, box[0] - 12), max(0, box[1] - 12), min(intr.width, box[2] + 12), min(intr.height, box[3] + 12))

        gp = estimate_ground_plane(depth, intr, [loose], params=params)
        meas, mask = measure_overhead_top(depth, intr, loose, ground_plane=gp, params=params)
        assert meas['status'] == 'ok', f'yaw={true_yaw_deg}: {meas}'
        inner = build_inner_square_mask(
            mask, intr, meas['center_mm'], meas['normal'],
            meas['plane_axes'], meas['yaw_rad'], meas['nominal_size_mm'], inner_scale=0.70,
        )
        hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)
        verdict = judge_overhead_layout(hsv, loose, thresholds, mask=inner)
        assert verdict.layout.startswith('split_'), f'yaw={true_yaw_deg}: {verdict}'
        directed = resolve_directed_yaw(meas['yaw_rad'], verdict.angle_deg)
        err_deg = abs(np.degrees(wrap_angle_pi(directed - np.radians(true_yaw_deg))))
        assert err_deg <= 2.0, f'yaw={true_yaw_deg}: got {np.degrees(directed):.2f} deg'


def test_region_grow_neighbor_fallback_and_suction_clearance():
    """验证裁剪框外生长、0mm 紧贴邻块回退防粘连，以及吸盘上方 55mm 净空遮挡判定。"""
    intr = Intrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480)
    params = OverheadParams(nominal_ground_z_mm=850.0, region_grow_pad_px=120)

    # 1. 裁剪 35% YOLO 框应通过共面生长完整恢复中心与朝向
    depth = np.full((intr.height, intr.width), 850, dtype=np.uint16)
    full_box = _draw_rotated_cube_scene(depth, None, intr, (0.0, 0.0), 200.0, 650.0, 12.0)
    cropped = (full_box[0], full_box[1], full_box[0] + int(round(0.65 * (full_box[2] - full_box[0]))), full_box[3])
    gp = estimate_ground_plane(depth, intr, [cropped], params=params)
    meas_crop, _ = measure_overhead_top(depth, intr, cropped, ground_plane=gp, params=params)
    assert meas_crop['status'] == 'ok'
    assert float(np.hypot(meas_crop['center_mm'][0], meas_crop['center_mm'][1])) <= 3.0

    # 2. 两块同高 200 mm 块 0mm 紧贴时，框住左块不应因外扩粘连而误拒绝
    depth_touch = np.full((intr.height, intr.width), 850, dtype=np.uint16)
    b1 = _draw_rotated_cube_scene(depth_touch, None, intr, (-100.0, 0.0), 200.0, 650.0, 0.0)
    _draw_rotated_cube_scene(depth_touch, None, intr, (100.0, 0.0), 200.0, 650.0, 0.0)
    gp_t = estimate_ground_plane(depth_touch, intr, (), params=params)
    meas_t, _ = measure_overhead_top(depth_touch, intr, b1, ground_plane=gp_t, params=params)
    assert meas_t['status'] == 'ok'
    assert float(np.hypot(meas_t['center_mm'][0] - (-100.0), meas_t['center_mm'][1])) <= 3.0

    # 3. 吸盘正上方净空检测：空旷时 graspable=True，中心 55mm 内有高出遮挡物时 graspable=False
    clr_free = evaluate_suction_clearance(depth, intr, meas_crop, params=params)
    assert clr_free['graspable'] is True
    cx_px = (full_box[0] + full_box[2]) // 2
    cy_px = (full_box[1] + full_box[3]) // 2
    depth[cy_px - 22:cy_px - 4, cx_px - 18:cx_px + 18] = 520  # 高出顶面 130 mm
    clr_blk = evaluate_suction_clearance(depth, intr, meas_crop, params=params)
    assert clr_blk['graspable'] is False
    assert clr_blk['clearance_obstacle_ratio'] > params.clearance_max_obstacle_ratio


def test_obb_roi_polygon_burst_and_diagnostic_projections():
    """验证 OBB 多边形 ROI 精确剔除角点干扰、整数边界不越界、burst 保留最佳旋转框与诊断反投影。"""
    intr = Intrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480)
    params = OverheadParams(nominal_ground_z_mm=850.0, region_grow_pad_px=0)
    depth = np.full((intr.height, intr.width), 850, dtype=np.uint16)
    color = np.full((intr.height, intr.width, 3), 80, dtype=np.uint8)

    # 旋转 45° 的 200 mm 方块 + 靠近其轴对齐外接框角落的较高杂物柱
    box = _draw_rotated_cube_scene(depth, color, intr, (0.0, 0.0), 200.0, 650.0, 45.0)
    # 在轴对齐角区（OBB 外部）放置一个干扰高物块（z=480mm），验证 OBB roi_polygon 能过滤它
    depth[box[1]:box[1] + 24, box[0]:box[0] + 24] = 480

    # 构造紧贴 45° 方块的整数顶点 OBB 多边形（覆盖中心区域，避开左上角干扰物）
    cx_px, cy_px = 320.0, 240.0
    half_diag = 100.0 * intr.fx / 650.0 * math.sqrt(2.0) + 4.0
    poly = [
        [float(round(cx_px)), float(round(cy_px - half_diag))],
        [float(round(cx_px + half_diag)), float(round(cy_px))],
        [float(round(cx_px)), float(round(cy_px + half_diag))],
        [float(round(cx_px - half_diag)), float(round(cy_px))],
    ]
    gp = estimate_ground_plane(depth, intr, [box], params=params)
    meas_obb, mask_obb = measure_overhead_top(
        depth, intr, box, ground_plane=gp, params=params, roi_polygon=poly,
    )
    assert meas_obb['status'] == 'ok'
    assert meas_obb['center_mm'][2] == pytest.approx(650.0, abs=3.0)
    assert meas_obb['obs_rect_px'] is not None and len(meas_obb['obs_rect_px']) == 4
    assert meas_obb['fit_square_px'] is not None and len(meas_obb['fit_square_px']) == 4
    assert np.count_nonzero(mask_obb) > params.min_top_points

    proj = project_plane_square_px(
        meas_obb['center_mm'], meas_obb['plane_axes'], meas_obb['yaw_rad'],
        meas_obb['nominal_size_mm'] * params.inner_mask_scale, intr,
    )
    assert proj is not None and len(proj) == 4

    # 拒框也应保留 diag_mask 与诊断字段，供 2x1 调试界面展示
    depth_hole = np.full((intr.height, intr.width), 850, dtype=np.uint16)
    hole_box = _draw_rotated_cube_scene(depth_hole, None, intr, (0.0, 0.0), 200.0, 650.0, 0.0)
    depth_hole[222:258, 302:338] = 0
    gp_h = estimate_ground_plane(depth_hole, intr, [hole_box], params=params)
    meas_rej, _ = measure_overhead_top(depth_hole, intr, hole_box, ground_plane=gp_h, params=params)
    assert meas_rej['status'] == 'no_plane'
    assert meas_rej['reason'] == 'insufficient_center_support'
    assert meas_rej.get('diag_mask') is not None
    assert meas_rej.get('fit_square_px') is not None

    # burst 合并应保留分数更高帧的旋转框角点，而不是被 90° 对称帧混平均
    poly_lo = [[10.0, 10.0], [50.0, 10.0], [50.0, 50.0], [10.0, 50.0]]
    poly_hi = [[12.0, 10.0], [52.0, 12.0], [50.0, 52.0], [10.0, 50.0]]
    merged = merge_burst_detections([
        [{'bbox_xyxy': [10, 10, 52, 52], 'class_id': 0, 'class_name': 'top', 'score': 0.72, 'obb_xyxyxyxy': poly_lo}],
        [{'bbox_xyxy': [10, 10, 52, 52], 'class_id': 0, 'class_name': 'top', 'score': 0.91, 'obb_xyxyxyxy': poly_hi}],
    ])
    assert len(merged) == 1
    assert merged[0]['obb_xyxyxyxy'] == poly_hi


def test_border_shadow_bridge_and_intact_near_dead_band_not_clipped():
    """边缘阴影桥接到图边或贴近远景零深度带但顶面完整时，不应误报 clipped_by_border；真贴图边仍拦截。"""
    intr = Intrinsics(fx=500.0, fy=500.0, cx=424.0, cy=240.0, width=848, height=480)
    params = OverheadParams(nominal_ground_z_mm=850.0)

    # 1. 视野中央 200mm 方块带一圈 0 深度立体阴影，且通过裂缝连到图像上/右边缘 -> 必须通过
    depth_bridge = np.full((intr.height, intr.width), 850, dtype=np.uint16)
    box_mid = _draw_rotated_cube_scene(depth_bridge, None, intr, (80.0, 10.0), 200.0, 650.0, 3.0)
    depth_bridge[box_mid[1] - 4:box_mid[3] + 4, box_mid[0] - 12:box_mid[0]] = 0
    depth_bridge[:box_mid[1], box_mid[0] - 8:box_mid[0] - 2] = 0
    depth_bridge[:40, box_mid[0] - 40:] = 0
    gp_bridge = estimate_ground_plane(depth_bridge, intr, [box_mid], params=params)
    meas_bridge, _ = measure_overhead_top(depth_bridge, intr, box_mid, ground_plane=gp_bridge, params=params)
    assert meas_bridge['status'] == 'ok', meas_bridge

    # 2. 贴近顶部大块零深度远背景带，但方块本身双边尺寸与填充率均完整 -> 不应误杀
    depth_near = np.full((intr.height, intr.width), 850, dtype=np.uint16)
    box_near = _draw_rotated_cube_scene(depth_near, None, intr, (-60.0, -90.0), 200.0, 650.0, 0.0)
    depth_near[:box_near[1], :] = 0
    gp_near = estimate_ground_plane(depth_near, intr, [box_near], params=params)
    meas_near, _ = measure_overhead_top(depth_near, intr, box_near, ground_plane=gp_near, params=params)
    assert meas_near['status'] == 'ok', meas_near

    # 3. 真正越过物理图像上边缘被截断（触及 row 0），即使剩余高度 >= 120mm 甚至接近完整尺寸，仍必须拦截
    for cy_mm in (-250.0, -220.0):
        depth_edge = np.full((intr.height, intr.width), 850, dtype=np.uint16)
        box_edge = _draw_rotated_cube_scene(depth_edge, None, intr, (0.0, cy_mm), 200.0, 650.0, 0.0)
        gp_edge = estimate_ground_plane(depth_edge, intr, [box_edge], params=params)
        meas_edge, _ = measure_overhead_top(depth_edge, intr, box_edge, ground_plane=gp_edge, params=params)
        assert meas_edge['status'] == 'no_plane'
        assert meas_edge['reason'] == 'clipped_by_border'

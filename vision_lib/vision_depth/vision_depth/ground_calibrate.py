"""从单次 RGB-D 快照自动标定桌面/地面参考平面并安全同步到 arm_vision.yaml。

用大白话说
    现场换机械臂观察高度或倾角后，按下快捷键或运行脚本，即可用当前快照的深度图
    自动重新拟合工作桌面/地面平面（自动避开物块以及桌面以外的远景地板），并用同一帧
    离线复跑交叉验收目标离地高度与倾角，通过后仅更新 YAML 中地面参考平面三项参数，
    完整保留注释且不破坏已定格的初始位基线预设。
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import math
from pathlib import Path
import re
import tempfile
from typing import Sequence

import numpy as np

from vision.depth.arm_overhead import (
    GroundPlane,
    OverheadParams,
    estimate_ground_plane,
    measure_overhead_top,
)
from vision.depth.types import Intrinsics

# Gemini 336L 848x480 对齐流兜底内参（仅在旧版快照无 intrinsics 且不足 2 目标时使用）
_DEFAULT_GEMINI336L_848X480 = (405.454, 405.320, 422.137, 238.385, 848, 480)


def recommend_ground_band_mm(camera_tilt_deg: float) -> float:
    """根据相机相对工作面的倾角推荐合适的地面深度带宽（mm）。"""
    tilt = abs(float(camera_tilt_deg))
    if tilt <= 12.0:
        return 90.0
    if tilt <= 18.0:
        return 120.0
    if tilt <= 28.0:
        return 150.0
    return 200.0


def infer_intrinsics_from_snapshot(
    result_json: dict | None,
    depth_shape: tuple[int, int],
) -> tuple[Intrinsics, str]:
    """从快照 result.json 获取或反推相机内参，返回 (Intrinsics, 来源说明)。"""
    h, w = int(depth_shape[0]), int(depth_shape[1])
    if isinstance(result_json, dict):
        intr = result_json.get('intrinsics')
        if isinstance(intr, dict) and all(k in intr for k in ('fx', 'fy', 'cx', 'cy')):
            return (
                Intrinsics(
                    fx=float(intr['fx']),
                    fy=float(intr['fy']),
                    cx=float(intr['cx']),
                    cy=float(intr['cy']),
                    width=int(intr.get('width', w)),
                    height=int(intr.get('height', h)),
                ),
                'result.json:intrinsics',
            )

        # 旧版快照未保存 intrinsics 时，利用 >=2 个有效目标的 (center_mm, center_px) 精确反推
        xs, ys, us, vs = [], [], [], []
        for obj in result_json.get('objects') or ():
            c_mm = obj.get('center_mm')
            c_px = obj.get('center_px')
            if (
                isinstance(c_mm, Sequence) and len(c_mm) == 3
                and isinstance(c_px, Sequence) and len(c_px) == 2
                and float(c_mm[2]) > 50.0
            ):
                xs.append(float(c_mm[0]) / float(c_mm[2]))
                ys.append(float(c_mm[1]) / float(c_mm[2]))
                us.append(float(c_px[0]))
                vs.append(float(c_px[1]))
        if len(xs) >= 2:
            x_arr, y_arr = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
            u_arr, v_arr = np.asarray(us, dtype=np.float64), np.asarray(vs, dtype=np.float64)
            if (x_arr.max() - x_arr.min()) > 0.05 and (y_arr.max() - y_arr.min()) > 0.02:
                fx, cx = np.polyfit(x_arr, u_arr, 1)
                fy, cy = np.polyfit(y_arr, v_arr, 1)
                if 150.0 < fx < 2000.0 and 150.0 < fy < 2000.0:
                    return (
                        Intrinsics(fx=float(fx), fy=float(fy), cx=float(cx), cy=float(cy), width=w, height=h),
                        'recovered_from_objects',
                    )

    fx0, fy0, cx0, cy0, w0, h0 = _DEFAULT_GEMINI336L_848X480
    sx, sy = w / float(w0), h / float(h0)
    return (
        Intrinsics(fx=fx0 * sx, fy=fy0 * sy, cx=cx0 * sx, cy=cy0 * sy, width=w, height=h),
        'fallback_gemini336l_default',
    )


def _background_depth_mask(
    depth_mm: np.ndarray,
    excluded_boxes: Sequence[Sequence[int]],
    valid_mask: np.ndarray | None,
    pad_px: int = 10,
) -> np.ndarray:
    h, w = depth_mm.shape
    mask = depth_mm > 0
    if valid_mask is not None:
        mask &= np.asarray(valid_mask, dtype=bool)
    for box in excluded_boxes:
        x1, y1, x2, y2 = (int(round(float(v))) for v in box)
        bx1, by1 = max(0, x1 - pad_px), max(0, y1 - pad_px)
        bx2, by2 = min(w, x2 + pad_px), min(h, y2 + pad_px)
        if bx2 > bx1 and by2 > by1:
            mask[by1:by2, bx1:bx2] = False
    return mask


def _candidate_depth_windows(
    depth_mm: np.ndarray,
    bg_mask: np.ndarray,
    objects: Sequence[dict],
    max_ground_z_mm: float | None,
) -> list[tuple[str, np.ndarray | None]]:
    """生成多组候选背景掩码，兼顾“桌面+桌外地板”与“平坦大场地”两种现场场景。"""
    bg_vals = depth_mm[bg_mask]
    if max_ground_z_mm is not None and max_ground_z_mm > 0:
        cap_mask = bg_mask & (depth_mm <= float(max_ground_z_mm))
        return [('manual_depth_cap', cap_mask)]

    windows: list[tuple[str, np.ndarray | None]] = []

    # 候选 1：基于已检出物块深度锚定工作桌面（塔顶 200 mm / 方块 350 mm，下方 80~580 mm）
    obj_zs = [
        float(obj['center_mm'][2])
        for obj in objects
        if obj.get('status') == 'ok'
        and isinstance(obj.get('center_mm'), Sequence)
        and len(obj['center_mm']) == 3
        and float(obj['center_mm'][2]) > 150.0
    ]
    if obj_zs:
        z_med = float(np.median(obj_zs))
        lo, hi = max(200.0, z_med + 60.0), z_med + 580.0
        m = bg_mask & (depth_mm >= lo) & (depth_mm <= hi)
        if int(np.count_nonzero(m)) >= 500:
            windows.append((f'target_anchored[{lo:.0f},{hi:.0f}]', m))

    # 候选 2：背景深度直方图主峰（空桌面且角落露出远景地板时，桌面通常是最近且占比最大的主峰）
    if len(bg_vals) >= 500:
        z_lo = max(200.0, float(np.percentile(bg_vals, 2)))
        z_hi = min(3500.0, float(np.percentile(bg_vals, 98)))
        if z_hi - z_lo >= 80.0:
            bins = np.arange(z_lo, z_hi + 80.0, 80.0)
            hist, edges = np.histogram(bg_vals, bins=bins)
            top_bins = np.argsort(hist)[::-1][:2]
            seen_centers: list[float] = []
            for bi in top_bins:
                if hist[bi] < 200:
                    continue
                zc = 0.5 * float(edges[bi] + edges[bi + 1])
                if any(abs(zc - prev) < 180.0 for prev in seen_centers):
                    continue
                seen_centers.append(zc)
                m = bg_mask & (depth_mm >= max(200.0, zc - 240.0)) & (depth_mm <= zc + 240.0)
                if int(np.count_nonzero(m)) >= 500:
                    windows.append((f'bg_peak[{zc - 240.0:.0f},{zc + 240.0:.0f}]', m))

    # 候选 3：全背景最远层默认模式（平坦大场地）
    windows.append(('full_far_layer', None))
    return windows


def _evaluate_candidate_plane(
    gp_raw: GroundPlane,
    depth_mm: np.ndarray,
    intrinsics: Intrinsics,
    excluded_boxes: Sequence[Sequence[int]],
    objects: Sequence[dict],
    valid_mask: np.ndarray | None,
    base_params: OverheadParams,
    candidate_tag: str,
) -> dict | None:
    """用候选平面构造真实运行参数，不加额外掩码重跑地面与目标验收。"""
    nz = float(gp_raw.normal[2])
    if abs(nz) < base_params.ground_min_nz:
        return None
    tilt_deg = math.degrees(math.acos(min(1.0, abs(nz))))
    if tilt_deg > 55.0:
        return None
    nom_z_mm = -float(gp_raw.d_mm) / nz
    if not (250.0 <= nom_z_mm <= 3500.0):
        return None

    band_mm = recommend_ground_band_mm(tilt_deg)
    verify_params = replace(
        base_params,
        nominal_ground_z_mm=float(nom_z_mm),
        nominal_ground_normal=tuple(float(v) for v in gp_raw.normal),
        ground_band_mm=float(band_mm),
    )

    # 关键：不传人工深度掩码，直接按真实运行时逻辑复跑 estimate_ground_plane
    gp = estimate_ground_plane(
        depth_mm,
        intrinsics,
        excluded_boxes=excluded_boxes,
        valid_mask=valid_mask,
        params=verify_params,
    )
    if gp is None or gp.source != 'ransac' or gp.inlier_ratio < 0.45:
        return None

    nz_v = float(gp.normal[2])
    tilt_v = math.degrees(math.acos(min(1.0, abs(nz_v))))
    nom_z_v = -float(gp.d_mm) / nz_v
    band_v = recommend_ground_band_mm(tilt_v)

    verified_objs: list[dict] = []
    matched_nominal_count = 0
    ok_count = 0
    height_errs: list[float] = []
    tilts: list[float] = []

    top_lo, top_hi = base_params.depth_top_height_band_mm
    blk_lo, blk_hi = base_params.depth_block_height_band_mm
    for idx, obj in enumerate(objects):
        box = obj.get('bbox_xyxy')
        if not box:
            continue
        meas, _ = measure_overhead_top(
            depth_mm,
            intrinsics,
            box,
            valid_mask=valid_mask,
            ground_plane=gp,
            params=verify_params,
            roi_polygon=obj.get('obb_xyxyxyxy'),
        )
        row = {
            'index': idx,
            'status': meas.get('status'),
            'reason': meas.get('reason'),
            'h_gnd_mm': meas.get('height_above_ground_mm'),
            'tilt_deg': meas.get('tilt_deg'),
            'edge_rms_mm': meas.get('edge_rms_mm'),
            'fill_ratio': meas.get('fill_ratio'),
            'extent_mm': meas.get('extent_mm'),
        }
        verified_objs.append(row)
        if meas.get('status') == 'ok' and meas.get('height_above_ground_mm') is not None:
            ok_count += 1
            h_mm = float(meas['height_above_ground_mm'])
            t_deg = float(meas.get('tilt_deg', 90.0))
            tilts.append(t_deg)
            err_top = abs(h_mm - float(base_params.top_nominal_mm))
            err_blk = abs(h_mm - float(base_params.block_nominal_mm))
            h_err = min(err_top, err_blk)
            height_errs.append(h_err)
            if (top_lo <= h_mm <= top_hi or blk_lo <= h_mm <= blk_hi) and t_deg <= 10.0:
                matched_nominal_count += 1

    mean_h_err = float(np.mean(height_errs)) if height_errs else 999.0
    mean_tilt = float(np.mean(tilts)) if tilts else 99.0
    # 综合评分：优先保证目标离地高度匹配 200/350 mm 且顶面水平，其次内点率高、离相机近（桌面优先于桌外地板）
    score = (
        matched_nominal_count * 100.0
        + ok_count * 20.0
        - min(mean_h_err, 200.0) * 0.25
        - min(mean_tilt, 30.0) * 1.5
        + float(gp.inlier_ratio) * 30.0
        - (nom_z_v / 1000.0) * 2.0
    )

    return {
        'ok': True,
        'reason': 'ok',
        'candidate_tag': candidate_tag,
        'score': float(score),
        'source': gp.source,
        'inlier_ratio': float(gp.inlier_ratio),
        'd_mm': float(gp.d_mm),
        'camera_tilt_deg': float(tilt_v),
        'nominal_ground_z_m': round(float(nom_z_v) / 1000.0, 4),
        'nominal_ground_normal': [round(float(v), 6) for v in gp.normal],
        'ground_band_mm': float(band_v),
        'matched_nominal_count': int(matched_nominal_count),
        'ok_object_count': int(ok_count),
        'verified_objects': verified_objs,
    }


def calibrate_ground_from_frame(
    depth_mm: np.ndarray,
    intrinsics: Intrinsics,
    objects: Sequence[dict] = (),
    base_params: OverheadParams | None = None,
    valid_mask: np.ndarray | None = None,
    max_ground_z_mm: float | None = None,
) -> dict:
    """对单帧深度图自动拟合最优工作平面并交叉验收，返回标定结果字典。"""
    params = base_params or OverheadParams()
    excluded_boxes = [
        [int(round(float(v))) for v in obj['bbox_xyxy']]
        for obj in objects
        if isinstance(obj.get('bbox_xyxy'), Sequence) and len(obj['bbox_xyxy']) == 4
    ]
    bg_mask = _background_depth_mask(depth_mm, excluded_boxes, valid_mask, pad_px=params.box_dilate_px)
    if int(np.count_nonzero(bg_mask)) < params.ground_min_points:
        return {'ok': False, 'reason': '背景有效深度像素不足，无法拟合地面'}

    windows = _candidate_depth_windows(depth_mm, bg_mask, objects, max_ground_z_mm)
    fit_params = replace(params, nominal_ground_z_mm=0.0, ground_band_mm=220.0)

    candidates: list[dict] = []
    for tag, win_mask in windows:
        if win_mask is None:
            eff_mask = valid_mask
        else:
            eff_mask = win_mask if valid_mask is None else (win_mask & np.asarray(valid_mask, dtype=bool))
        gp_raw = estimate_ground_plane(
            depth_mm,
            intrinsics,
            excluded_boxes=excluded_boxes,
            valid_mask=eff_mask,
            params=fit_params,
        )
        if gp_raw is None:
            continue
        evaluated = _evaluate_candidate_plane(
            gp_raw, depth_mm, intrinsics, excluded_boxes, objects, valid_mask, params, tag
        )
        if evaluated is not None:
            candidates.append(evaluated)

    if not candidates:
        return {'ok': False, 'reason': '未能通过 RANSAC 稳定拟合地面/桌面平面（请确保画面可见足够桌面）'}

    best = max(candidates, key=lambda item: item['score'])
    if best['inlier_ratio'] < 0.55:
        best['ok'] = False
        best['reason'] = f'地面内点率过低 ({best["inlier_ratio"] * 100:.1f}% < 55%)，请调整姿态重试'
        return best

    # 若画面中存在已知物块但一个都没对齐到合法高度，给出明确提示避免误把桌外地板写进配置
    if excluded_boxes and best['ok_object_count'] > 0 and best['matched_nominal_count'] == 0:
        heights = [
            f"{o['h_gnd_mm']:.0f}mm"
            for o in best['verified_objects']
            if o.get('h_gnd_mm') is not None
        ]
        best['ok'] = False
        best['reason'] = (
            f'拟合平面与物块高度不匹配（重算高度 {", ".join(heights)}，可能误吸到桌外地板），'
            f'请挡住桌外或传 --max-ground-z 限制深度'
        )
        return best

    return best


def resolve_safe_sync_target(active_yaml_path: str | Path) -> Path:
    """若当前加载的是定格基线 presets/initial_pose，自动重定向到 configs/arm_vision.yaml。"""
    p = Path(active_yaml_path).expanduser().resolve()
    parts = set(p.parts)
    if 'presets' in parts and 'initial_pose' in parts:
        # .../configs/presets/initial_pose/arm_vision.yaml -> .../configs/arm_vision.yaml
        for parent in p.parents:
            if parent.name == 'configs':
                return parent / 'arm_vision.yaml'
        return p.parent / 'arm_vision.yaml'
    return p


def _replace_yaml_scalar(text: str, key: str, value_str: str) -> tuple[str, bool]:
    pattern = re.compile(rf'^(\s*{re.escape(key)}\s*:\s*).*$', re.MULTILINE)
    new_text, count = pattern.subn(rf'\g<1>{value_str}', text, count=1)
    return new_text, count > 0


def update_arm_vision_yaml(
    source_yaml: str | Path,
    calib: dict,
    *,
    output_yaml: str | Path | None = None,
    validator=None,
) -> Path:
    """将标定好的地面平面三项参数安全写入 YAML（完整保留注释），写前校验合法性。"""
    if not calib.get('ok'):
        raise ValueError(f"refusing to write unverified calibration: {calib.get('reason')}")

    src = Path(source_yaml).expanduser().resolve()
    dst = Path(output_yaml).expanduser().resolve() if output_yaml is not None else src
    if 'presets' in dst.parts and 'initial_pose' in dst.parts:
        raise ValueError(f'refusing to overwrite frozen initial_pose baseline: {dst}')

    text = src.read_text(encoding='utf-8')
    nom_z = float(calib['nominal_ground_z_m'])
    norm = [float(v) for v in calib['nominal_ground_normal']]
    band = float(calib['ground_band_mm'])
    d_mm = float(calib['d_mm'])
    tilt = float(calib['camera_tilt_deg'])
    inlier_pct = float(calib['inlier_ratio']) * 100.0
    stamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    norm_str = f'[{norm[0]:.6f}, {norm[1]:.6f}, {norm[2]:.6f}]'
    text, ok1 = _replace_yaml_scalar(text, 'nominal_ground_z_m', f'{nom_z:.4f}')
    text, ok2 = _replace_yaml_scalar(text, 'nominal_ground_normal', norm_str)
    text, ok3 = _replace_yaml_scalar(text, 'ground_band_mm', f'{band:.1f}')
    if not (ok1 and ok2 and ok3):
        raise ValueError(f'{src}: missing nominal_ground_z_m / nominal_ground_normal / ground_band_mm keys')

    # 更新/插入一行简明标定时间戳注释（不影响既有结构）
    calib_note = (
        f'  # [auto-calib {stamp}] RANSAC 内点率 {inlier_pct:.1f}%，'
        f'd_mm={d_mm:.2f} mm，Z={nom_z * 1000.0:.2f} mm，倾角 {tilt:.2f}°'
    )
    auto_note_re = re.compile(r'^  # \[auto-calib [^\n]*$', re.MULTILINE)
    if auto_note_re.search(text):
        text = auto_note_re.sub(calib_note, text, count=1)
    else:
        text = re.sub(
            r'^(\s*nominal_ground_z_m\s*:)',
            calib_note + '\n' + r'\1',
            text,
            count=1,
            flags=re.MULTILINE,
        )

    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode='w', encoding='utf-8', dir=str(dst.parent), prefix='.tmp_arm_vision_', suffix='.yaml', delete=False
    ) as tmp:
        tmp.write(text)
        tmp_path = Path(tmp.name)

    try:
        if validator is not None:
            validator(tmp_path)
        tmp_path.replace(dst)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return dst

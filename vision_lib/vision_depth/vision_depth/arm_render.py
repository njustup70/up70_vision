"""俯视机械臂视觉新版 2x1 调试窗口渲染：上双图（彩图 + 深度 3D 拟合框）+ 下诊断表格。"""

from __future__ import annotations

import math

import cv2
import numpy as np

from vision.depth.arm_overhead import OverheadParams

_ACTIVE_MASK_COLOR = (0, 255, 255)   # BGR 黄色：可吸目标顶面内点
_BLOCKED_MASK_COLOR = (0, 100, 255)  # BGR 橙红：不可吸/受阻目标顶面

_BG_CANVAS = (18, 20, 24)
_BG_BAR = (26, 29, 36)
_BG_SUBBAR = (32, 36, 44)
_BG_ROW_EVEN = (22, 24, 30)
_BG_ROW_ODD = (28, 31, 38)
_BORDER_LINE = (54, 58, 68)

_CLR_TEXT = (232, 236, 240)
_CLR_DIM = (150, 156, 168)
_CLR_OK = (90, 235, 110)
_CLR_BLK = (50, 145, 255)
_CLR_REJ = (110, 115, 235)
_CLR_ALERT = (95, 100, 255)
_CLR_REJ_BOX = (130, 130, 140)
_CLR_REJ_DEPTH = (75, 95, 225)
_CLR_FIT_SQ = (255, 255, 0)
_CLR_OBS_RECT = (220, 220, 220)
_CLR_MASK_OUTER = (0, 255, 255)
_CLR_MASK_HOLE = (0, 130, 255)
_CLR_INNER_BOX = (150, 255, 255)

_SHORT_REJECT_MAP = {
    'empty_bbox': 'empty',
    'insufficient_points': 'pts',
    'below_min_object_height': 'h_lo',
    'beyond_max_object_z': 'z_hi',
    'insufficient_eroded_points': 'erode',
    'too_few_plane_inliers': 'pts',
    'degenerate_plane': 'degen',
    'invalid_extent': 'extent',
    'low_fill_ratio': 'fill',
    'clipped_by_border': 'border',
    'insufficient_center_support': 'ctr',
    'high_square_fit_residual': 'rms',
    'below_foreground_top': 'fg',
    'ambiguous_planes': 'ambig',
    'no_valid_plane': 'no_pln',
    'dedup_3d_xy': 'dedup',
    'below_ground_min_height': 'h_lo',
    'above_max_ground_height': 'h_hi',
}

_SHORT_LABEL_MAP = {
    'top_split': 'split',
    'top_red': 't_red',
    'top_blue': 't_blu',
    'block_red': 'b_red',
    'block_blue': 'b_blu',
    'unknown': 'unk',
}


def colorize_depth(depth: np.ndarray, max_mm: int = 2000) -> np.ndarray:
    """以固定 0–2000 mm 色标显示深度；零值涂黑，超过上限的值饱和。"""
    if depth.ndim != 2 or depth.dtype != np.uint16 or max_mm <= 0:
        raise ValueError('depth must be uint16 mm and max_mm positive')
    scaled = np.clip(depth.astype(np.float32) * (255.0 / max_mm), 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(scaled, cv2.COLORMAP_JET)
    colored[depth == 0] = 0
    return colored


def _ascii(text: str) -> str:
    return str(text).encode('ascii', errors='replace').decode('ascii')


def _put_text(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    scale: float = 0.44,
    color: tuple[int, int, int] = _CLR_TEXT,
    thickness: int = 1,
) -> None:
    cv2.putText(
        img, _ascii(text), org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA
    )


def _draw_dashed_line(
    img: np.ndarray,
    pt1: tuple[float, float],
    pt2: tuple[float, float],
    color: tuple[int, int, int],
    thickness: int = 1,
    dash: int = 6,
    gap: int = 4,
) -> None:
    x1, y1 = float(pt1[0]), float(pt1[1])
    x2, y2 = float(pt2[0]), float(pt2[1])
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 1.0:
        return
    ux, uy = (x2 - x1) / dist, (y2 - y1) / dist
    step = float(max(2, dash + gap))
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash)
        p_a = (int(round(x1 + ux * pos)), int(round(y1 + uy * pos)))
        p_b = (int(round(x1 + ux * end)), int(round(y1 + uy * end)))
        cv2.line(img, p_a, p_b, color, thickness, cv2.LINE_AA)
        pos += step


def _draw_poly(
    img: np.ndarray,
    pts_px: list[list[float]] | None,
    color: tuple[int, int, int],
    thickness: int = 2,
    dashed: bool = False,
) -> None:
    if not pts_px or len(pts_px) < 3:
        return
    if dashed:
        for i in range(len(pts_px)):
            _draw_dashed_line(img, pts_px[i], pts_px[(i + 1) % len(pts_px)], color, thickness)
        return
    arr = np.round(np.asarray(pts_px, dtype=np.float64)).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(img, [arr], True, color, thickness, cv2.LINE_AA)


def _draw_dashed_rect(
    img: np.ndarray,
    box: list[int] | tuple[int, int, int, int],
    color: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    x1, y1, x2, y2 = (int(round(float(v))) for v in box)
    if x2 <= x1 or y2 <= y1:
        return
    pts = [[x1, y1], [x2 - 1, y1], [x2 - 1, y2 - 1], [x1, y2 - 1]]
    _draw_poly(img, pts, color, thickness=thickness, dashed=True)


def _draw_mask_contours(
    img: np.ndarray,
    mask: np.ndarray | None,
    outer_color: tuple[int, int, int],
    hole_color: tuple[int, int, int],
    thickness: int = 1,
    outline: bool = True,
) -> None:
    if mask is None:
        return
    mask_u8 = (np.asarray(mask) > 0).astype(np.uint8) * 255
    if not np.any(mask_u8):
        return
    contours, hierarchy = cv2.findContours(mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        return
    if outline:
        cv2.drawContours(img, contours, -1, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    for idx, cnt in enumerate(contours):
        is_hole = int(hierarchy[0][idx][3]) >= 0
        col = hole_color if is_hole else outer_color
        cv2.drawContours(img, [cnt], -1, col, thickness, cv2.LINE_AA)


def _draw_cross_and_yaw(
    img: np.ndarray,
    center_px: list[float] | tuple[float, float] | None,
    yaw_rad: float | None,
    graspable: bool,
    active: bool,
) -> None:
    if center_px is None:
        return
    pt = (int(round(center_px[0])), int(round(center_px[1])))
    if not active:
        cv2.drawMarker(img, pt, (0, 0, 0), cv2.MARKER_TILTED_CROSS, 10, 2, cv2.LINE_AA)
        cv2.drawMarker(img, pt, (150, 150, 230), cv2.MARKER_TILTED_CROSS, 8, 1, cv2.LINE_AA)
        return
    for color, size, thick in (((0, 0, 0), 16, 4), ((255, 255, 255), 14, 2), ((255, 0, 255), 12, 1)):
        cv2.drawMarker(img, pt, color, cv2.MARKER_CROSS, size, thick, cv2.LINE_AA)
    if yaw_rad is not None:
        axis_len = 40
        dx = int(round(axis_len * math.cos(float(yaw_rad))))
        dy = int(round(axis_len * math.sin(float(yaw_rad))))
        end_pt = (pt[0] + dx, pt[1] + dy)
        arrow_color = _CLR_OK if graspable else _CLR_BLK
        cv2.arrowedLine(img, pt, end_pt, (0, 0, 0), 4, cv2.LINE_AA, tipLength=0.28)
        cv2.arrowedLine(img, pt, end_pt, arrow_color, 2, cv2.LINE_AA, tipLength=0.28)


def _rect_overlap_area(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    return max(0, ix2 - ix1) * max(0, iy2 - iy1)


def _place_pill_badge(
    img: np.ndarray,
    placed_rects: list[tuple[int, int, int, int]],
    box: list[int] | tuple[int, int, int, int],
    text: str,
    border_color: tuple[int, int, int],
    text_color: tuple[int, int, int] = (245, 245, 245),
) -> None:
    """在检测框附近绘制半透明黑底胶囊短角标，自动避让已放置的角标矩形。"""
    h, w = img.shape[:2]
    safe = _ascii(text)
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.39, 1
    (tw, th), baseline = cv2.getTextSize(safe, font, scale, thick)
    pad_x, pad_y = 5, 3
    pill_w = min(w - 4, tw + 2 * pad_x)
    pill_h = min(h - 4, th + baseline + 2 * pad_y)
    if pill_w <= 2 or pill_h <= 2:
        return

    bx1, by1, bx2, by2 = (int(round(float(v))) for v in box)
    bx1, bx2 = max(0, min(bx1, w - 1)), max(0, min(bx2, w))
    by1, by2 = max(0, min(by1, h - 1)), max(0, min(by2, h))

    def _clamp(rx: int, ry: int) -> tuple[int, int, int, int]:
        cx = max(2, min(rx, w - pill_w - 2))
        cy = max(2, min(ry, h - pill_h - 2))
        return (cx, cy, cx + pill_w, cy + pill_h)

    candidates = [
        _clamp(bx1, by1 - pill_h - 3),
        _clamp(bx1 + 3, by1 + 3),
        _clamp(bx1 + 3, by2 - pill_h - 3),
        _clamp(bx1, by2 + 3),
        _clamp(bx2 - pill_w - 3, by1 + 3),
        _clamp(bx2 + 3, by1),
        _clamp(bx1 - pill_w - 3, by1),
    ]
    step_y = pill_h + 4
    for mult in range(1, 5):
        candidates.append(_clamp(bx1 + 3, by1 + 3 + mult * step_y))
        candidates.append(_clamp(bx1, by1 - pill_h - 3 - mult * step_y))

    best_rect = candidates[0]
    best_overlap = 10 ** 12
    for cand in candidates:
        ov = sum(_rect_overlap_area(cand, other) for other in placed_rects)
        if ov < best_overlap:
            best_overlap = ov
            best_rect = cand
            if ov == 0:
                break

    placed_rects.append(best_rect)
    rx1, ry1, rx2, ry2 = best_rect
    roi = img[ry1:ry2, rx1:rx2]
    bg = np.full_like(roi, (14, 16, 20))
    img[ry1:ry2, rx1:rx2] = (roi.astype(np.float32) * 0.30 + bg.astype(np.float32) * 0.70).astype(np.uint8)
    cv2.rectangle(img, (rx1, ry1), (rx2 - 1, ry2 - 1), border_color, 1, cv2.LINE_AA)
    cv2.putText(img, safe, (rx1 + pad_x, ry1 + pad_y + th), font, scale, text_color, thick, cv2.LINE_AA)


def _short_reject_code(reason: str | None) -> str:
    r = str(reason or 'rej')
    if r.startswith('excessive_top_tilt'):
        return 'tilt'
    return _SHORT_REJECT_MAP.get(r, r[:8])


def _obj_reject_reason(obj: dict) -> str | None:
    if obj.get('rejected_reason'):
        return str(obj['rejected_reason'])
    if obj.get('status') != 'ok':
        return str(obj.get('reason') or 'rejected')
    return None


def _resolve_params(scene: dict) -> dict:
    defaults = OverheadParams()
    raw = scene.get('params') or {}
    keys = (
        'max_top_tilt_deg', 'min_top_extent_mm', 'max_top_extent_mm',
        'max_top_aspect_ratio', 'min_top_fill_ratio', 'min_center_support_ratio',
        'fixed_fit_max_residual_mm', 'clearance_max_obstacle_ratio',
        'ground_min_height_mm', 'max_ground_height_mm',
    )
    return {k: raw.get(k, getattr(defaults, k)) for k in keys}


def _match_targets(objects: list[dict], targets: list[dict]) -> list[dict | None]:
    matched: list[dict | None] = []
    for obj in objects:
        slot = obj.get('assigned_slot')
        gt = None
        if isinstance(slot, str) and slot.startswith('target_'):
            try:
                t_idx = int(slot.split('_', 1)[1])
                if 0 <= t_idx < len(targets):
                    gt = targets[t_idx]
            except ValueError:
                gt = None
        matched.append(gt)
    return matched


def _depth_reject_badge(idx: int, obj: dict, reason: str, p: dict) -> str:
    if reason == 'low_fill_ratio' and obj.get('fill_ratio') is not None:
        return f"#{idx} fill={obj['fill_ratio']:.2f}<{p['min_top_fill_ratio']:.2f}"
    if reason.startswith('excessive_top_tilt') and obj.get('tilt_deg') is not None:
        return f"#{idx} tilt={obj['tilt_deg']:.1f}>{p['max_top_tilt_deg']:.0f}"
    if reason == 'high_square_fit_residual' and obj.get('edge_rms_mm') is not None:
        return f"#{idx} rms={obj['edge_rms_mm']:.1f}>{p['fixed_fit_max_residual_mm']:.0f}"
    if reason == 'insufficient_center_support' and obj.get('center_support_ratio') is not None:
        return f"#{idx} sup={obj['center_support_ratio']:.2f}<{p['min_center_support_ratio']:.2f}"
    if reason == 'invalid_extent' and obj.get('extent_mm'):
        l_mm, s_mm = obj['extent_mm']
        return f"#{idx} ext={l_mm:.0f}x{s_mm:.0f}"
    if reason == 'clipped_by_border' and obj.get('border_touch_px') is not None:
        return f"#{idx} border={obj['border_touch_px']}px"
    if reason in ('above_max_ground_height', 'below_ground_min_height') and obj.get('height_above_ground_mm') is not None:
        h_mm = float(obj['height_above_ground_mm'])
        if reason == 'above_max_ground_height':
            return f"#{idx} h={h_mm:.0f}>{p['max_ground_height_mm']:.0f}"
        return f"#{idx} h={h_mm:.0f}<{p['ground_min_height_mm']:.0f}"
    return f"#{idx} REJ:{_short_reject_code(reason)}"


def _format_pub_summary(scene: dict) -> str:
    parts = []
    if scene.get('warning'):
        parts.append(f"WARN={scene['warning']}")
    targets = scene.get('targets') or []
    parts.append(f"N={len(targets)}")
    for idx, gt in enumerate(targets[:4]):
        x, y, z = gt['center_m']
        yaw_deg = math.degrees(float(gt['yaw_rad']))
        ok_tag = 'ok' if gt.get('graspable', True) else 'no'
        parts.append(
            f"#{idx}:st={gt['state']}({gt['label']},{ok_tag})@"
            f"({x:+.3f},{y:+.3f},{z:+.3f})m yaw={yaw_deg:+.1f}d"
        )
    return ' '.join(parts)


def _format_reject_detail(obj: dict, reason: str, p: dict) -> str:
    notes: list[str] = []
    if reason == 'low_fill_ratio' and obj.get('fill_ratio') is not None:
        notes.append(f"fill={obj['fill_ratio']:.2f}<{p['min_top_fill_ratio']:.2f}")
    elif reason.startswith('excessive_top_tilt') and obj.get('tilt_deg') is not None:
        notes.append(f"tilt={obj['tilt_deg']:.1f}d>{p['max_top_tilt_deg']:.1f}d")
    elif reason == 'high_square_fit_residual' and obj.get('edge_rms_mm') is not None:
        notes.append(f"rms={obj['edge_rms_mm']:.1f}>{p['fixed_fit_max_residual_mm']:.1f}mm")
    elif reason == 'insufficient_center_support' and obj.get('center_support_ratio') is not None:
        notes.append(f"sup={obj['center_support_ratio']:.2f}<{p['min_center_support_ratio']:.2f}")
    elif reason == 'invalid_extent' and obj.get('extent_mm'):
        l_mm, s_mm = obj['extent_mm']
        notes.append(f"ext={l_mm:.0f}x{s_mm:.0f} [{p['min_top_extent_mm']:.0f}..{p['max_top_extent_mm']:.0f}]")
    elif reason == 'clipped_by_border' and obj.get('border_touch_px') is not None:
        notes.append(f"touch={obj['border_touch_px']}px>=6")
    elif reason in ('above_max_ground_height', 'below_ground_min_height') and obj.get('height_above_ground_mm') is not None:
        h_mm = float(obj['height_above_ground_mm'])
        bound = f">{p['max_ground_height_mm']:.0f}" if reason == 'above_max_ground_height' else f"<{p['ground_min_height_mm']:.0f}"
        notes.append(f"h_gnd={h_mm:.0f}mm{bound}")

    # 额外补充同时越界的指标，便于一次看清多重卡点
    if not reason.startswith('excessive_top_tilt') and obj.get('tilt_deg') is not None:
        if float(obj['tilt_deg']) > float(p['max_top_tilt_deg']):
            notes.append(f"tilt={obj['tilt_deg']:.1f}d>{p['max_top_tilt_deg']:.1f}d")
    if reason != 'low_fill_ratio' and obj.get('fill_ratio') is not None:
        if float(obj['fill_ratio']) < float(p['min_top_fill_ratio']):
            notes.append(f"fill={obj['fill_ratio']:.2f}<{p['min_top_fill_ratio']:.2f}")
    detail = ' | '.join(notes)
    return f"  -> REJECT: {reason}" + (f" ({detail})" if detail else '')


def _format_color_cell(obj: dict, compact: bool) -> str:
    layout = str(obj.get('color_layout') or 'unknown')
    r = obj.get('color_red_ratio')
    b = obj.get('color_blue_ratio')
    if layout == 'unknown':
        reason = str(obj.get('color_reason') or '')
        rb = f" R={r:.2f} B={b:.2f}" if r is not None and b is not None else ''
        return f"unk({reason[:10]}{rb})" if compact else f"unknown({reason}{rb})"
    if r is not None and b is not None:
        return f"{layout} R={r:.2f} B={b:.2f}"
    return layout


def _draw_top_bar(
    canvas: np.ndarray,
    result: dict,
    stats: dict,
    continuous: bool,
    capturing: bool,
    top_h: int,
) -> None:
    w = canvas.shape[1]
    cv2.rectangle(canvas, (0, 0), (w - 1, top_h - 1), _BG_BAR, -1)
    cv2.line(canvas, (0, top_h - 1), (w - 1, top_h - 1), _BORDER_LINE, 1)

    if capturing:
        mode_tag, mode_col = '[CAPTURING]', (0, 200, 255)
    elif continuous:
        mode_tag, mode_col = '[CONTINUOUS]', _CLR_OK
    else:
        mode_tag, mode_col = '[STANDBY]', (255, 210, 120)

    _put_text(canvas, mode_tag, (12, 23), scale=0.50, color=mode_col, thickness=2)
    (mw, _), _ = cv2.getTextSize(mode_tag, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)

    gp = result.get('ground_plane')
    gp_text = f"{gp['source']} ({gp['inlier_ratio']:.0%})" if gp else 'none'
    t = result.get('timing_ms') or {}
    total_ms = float(t.get('total', 0.0))
    yolo_ms = float(t.get('inference', 0.0))
    geom_ms = float(t.get('geometry_color', 0.0))
    fps_c = float(stats.get('color_fps', 0.0))
    fps_d = float(stats.get('depth_fps', 0.0))
    burst = int(result.get('burst_count', 1))

    info_line = (
        f"RGB/D: {fps_c:.1f}/{fps_d:.1f} fps | Burst: {burst} | "
        f"Ground: {gp_text} | Total: {total_ms:.0f}ms (yolo {yolo_ms:.0f} / geom {geom_ms:.0f})"
    )
    info_scale = 0.45 if w >= 1200 else 0.37
    _put_text(canvas, info_line, (12 + mw + 14, 23), scale=info_scale, color=_CLR_TEXT)

    warn = (result.get('scene') or {}).get('warning')
    if warn:
        warn_str = f"WARN: {warn}"
        (ww, _), _ = cv2.getTextSize(_ascii(warn_str), cv2.FONT_HERSHEY_SIMPLEX, info_scale, 1)
        wx = max(12 + mw + 14, w - ww - 14)
        _put_text(canvas, warn_str, (wx, 23), scale=info_scale, color=_CLR_BLK)


def _draw_footer(canvas: np.ndarray, scene: dict, footer_h: int) -> None:
    h, w = canvas.shape[:2]
    y0 = h - footer_h
    cv2.rectangle(canvas, (0, y0), (w - 1, h - 1), _BG_BAR, -1)
    cv2.line(canvas, (0, y0), (w - 1, y0), _BORDER_LINE, 1)

    keys_str = 'Keys: Space/C=cap P=cont M=mask D=dep G=fit S=snap B=calib Q=quit'
    scale = 0.43 if w >= 1200 else 0.36
    (kw, _), _ = cv2.getTextSize(keys_str, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    keys_x = max(12, w - kw - 12)
    _put_text(canvas, keys_str, (keys_x, y0 + 20), scale=scale, color=_CLR_DIM)

    pub_str = f"PUB: {_format_pub_summary(scene)}"
    max_pub_w = max(80, keys_x - 24)
    while len(pub_str) > 12:
        (pw, _), _ = cv2.getTextSize(_ascii(pub_str), cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        if pw <= max_pub_w:
            break
        pub_str = pub_str[:-4] + '...'
    _put_text(canvas, pub_str, (12, y0 + 20), scale=scale, color=_CLR_TEXT)


def _render_image_pair(
    result: dict,
    overlay: bool,
    depth_visible: bool,
    show_fit: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    image = result['image'].copy()
    depth_image = None
    if depth_visible:
        if 'depth_color' not in result:
            result['depth_color'] = colorize_depth(result['depth'])
        depth_image = result['depth_color'].copy()

    scene = result.get('scene') or {}
    objects = result.get('objects') or []
    targets = scene.get('targets') or []
    matched = _match_targets(objects, targets)
    params = _resolve_params(scene)

    placed_rgb: list[tuple[int, int, int, int]] = []
    placed_dep: list[tuple[int, int, int, int]] = []

    for idx, (obj, gt) in enumerate(zip(objects, matched)):
        rej_reason = _obj_reject_reason(obj)
        active = obj.get('status') == 'ok' and rej_reason is None
        graspable = bool(obj.get('graspable', True))
        box = obj['bbox_xyxy']
        x1, y1, x2, y2 = (int(round(float(v))) for v in box)
        obb = obj.get('obb_xyxyxyxy')

        if active:
            box_col = _CLR_OK if graspable else _CLR_BLK
            if overlay and obj.get('top_mask') is not None:
                mask = obj['top_mask'] > 0
                tint = _ACTIVE_MASK_COLOR if graspable else _BLOCKED_MASK_COLOR
                image[mask] = (image[mask].astype(np.float32) * 0.72 + np.array(tint, dtype=np.float32) * 0.28).astype(np.uint8)
            if overlay and show_fit and obj.get('inner_square_px'):
                _draw_poly(image, obj['inner_square_px'], _CLR_INNER_BOX, thickness=1, dashed=True)
            if obb:
                _draw_poly(image, obb, box_col, thickness=2, dashed=False)
            else:
                cv2.rectangle(image, (x1, y1), (max(x1, x2 - 1), max(y1, y2 - 1)), box_col, 2, cv2.LINE_AA)
            yaw_val = gt['yaw_rad'] if gt is not None else obj.get('output_yaw_rad', obj.get('yaw_rad'))
            _draw_cross_and_yaw(image, obj.get('center_px'), yaw_val, graspable, active=True)

            if gt is not None:
                st = int(gt['state'])
                if not graspable:
                    rgb_badge = f"#{idx} st={st} BLK"
                elif st == 0:
                    rgb_badge = f"#{idx} st=0 NO-CLR"
                else:
                    rgb_badge = f"#{idx} st={st} {float(obj.get('score', 0.0)):.2f}"
            else:
                rgb_badge = f"#{idx} {obj.get('class_name', 'obj')} {float(obj.get('score', 0.0)):.2f}"
            _place_pill_badge(image, placed_rgb, box, rgb_badge, box_col)
        else:
            if obb:
                _draw_poly(image, obb, _CLR_REJ_BOX, thickness=1, dashed=True)
            else:
                _draw_dashed_rect(image, box, _CLR_REJ_BOX, thickness=1)
            rgb_badge = f"#{idx} REJ:{_short_reject_code(rej_reason)}"
            _place_pill_badge(image, placed_rgb, box, rgb_badge, _CLR_REJ, text_color=(220, 210, 210))

        if depth_image is not None:
            if active:
                _draw_mask_contours(depth_image, obj.get('top_mask'), _CLR_MASK_OUTER, _CLR_MASK_HOLE, thickness=1, outline=True)
                if show_fit:
                    _draw_poly(depth_image, obj.get('obs_rect_px'), (0, 0, 0), thickness=2, dashed=True)
                    _draw_poly(depth_image, obj.get('obs_rect_px'), _CLR_OBS_RECT, thickness=1, dashed=True)
                    _draw_poly(depth_image, obj.get('fit_square_px'), (0, 0, 0), thickness=4, dashed=False)
                    _draw_poly(depth_image, obj.get('fit_square_px'), _CLR_FIT_SQ, thickness=2, dashed=False)
                yaw_val = gt['yaw_rad'] if gt is not None else obj.get('output_yaw_rad', obj.get('yaw_rad'))
                _draw_cross_and_yaw(depth_image, obj.get('center_px'), yaw_val, graspable, active=True)

                parts = [f"#{idx}"]
                if obj.get('nominal_size_mm'):
                    parts.append(f"{int(round(float(obj['nominal_size_mm'])))}mm")
                if obj.get('height_above_ground_mm') is not None:
                    parts.append(f"h={float(obj['height_above_ground_mm']):.0f}")
                if obj.get('edge_rms_mm') is not None:
                    parts.append(f"rms={float(obj['edge_rms_mm']):.1f}")
                _place_pill_badge(depth_image, placed_dep, box, ' '.join(parts), box_col)
            else:
                if obb:
                    _draw_poly(depth_image, obb, (90, 90, 100), thickness=1, dashed=True)
                else:
                    _draw_dashed_rect(depth_image, box, (90, 90, 100), thickness=1)
                diag_mask = obj.get('diag_mask') if obj.get('diag_mask') is not None else obj.get('top_mask')
                _draw_mask_contours(depth_image, diag_mask, _CLR_REJ_DEPTH, (40, 160, 255), thickness=1, outline=True)
                if show_fit:
                    _draw_poly(depth_image, obj.get('obs_rect_px'), (0, 0, 0), thickness=2, dashed=True)
                    _draw_poly(depth_image, obj.get('obs_rect_px'), _CLR_REJ_DEPTH, thickness=1, dashed=True)
                    _draw_poly(depth_image, obj.get('fit_square_px'), (0, 0, 0), thickness=2, dashed=True)
                    _draw_poly(depth_image, obj.get('fit_square_px'), (210, 195, 65), thickness=1, dashed=True)
                _draw_cross_and_yaw(depth_image, obj.get('center_px'), None, False, active=False)
                dep_badge = _depth_reject_badge(idx, obj, str(rej_reason), params)
                _place_pill_badge(depth_image, placed_dep, box, dep_badge, _CLR_REJ, text_color=(230, 210, 210))

    return image, depth_image


def _table_rows_plan(
    objects: list[dict],
    matched: list[dict | None],
    params: dict,
    max_rows: int = 8,
) -> tuple[list[dict], int]:
    rows: list[dict] = []
    for idx, (obj, gt) in enumerate(zip(objects[:max_rows], matched[:max_rows])):
        rej_reason = _obj_reject_reason(obj)
        active = obj.get('status') == 'ok' and rej_reason is None
        graspable = bool(obj.get('graspable', True))

        detail_line = None
        detail_color = _CLR_DIM
        if not active:
            sts = 'REJ'
            sts_col = _CLR_REJ
            detail_line = _format_reject_detail(obj, str(rej_reason), params)
            detail_color = (120, 130, 245)
        elif not graspable:
            sts = 'BLK'
            sts_col = _CLR_BLK
            obs = obj.get('clearance_obstacle_ratio')
            sup = obj.get('center_support_ratio')
            blk_notes = []
            if obs is not None and float(obs) > float(params['clearance_max_obstacle_ratio']):
                blk_notes.append(f"clearance_obs={float(obs):.1%}>{float(params['clearance_max_obstacle_ratio']):.1%}")
            if sup is not None and float(sup) < float(params['min_center_support_ratio']):
                blk_notes.append(f"center_sup={float(sup):.2f}<{float(params['min_center_support_ratio']):.2f}")
            detail_line = '  -> BLOCKED: ' + (' | '.join(blk_notes) if blk_notes else 'suction_clearance')
            detail_color = _CLR_BLK
        else:
            sts = 'OK'
            sts_col = _CLR_OK
            if gt is not None and int(gt['state']) == 0:
                detail_line = f"  -> COLOR: {_format_color_cell(obj, compact=False)}"
                detail_color = (120, 200, 240)

        rows.append({
            'idx': idx,
            'obj': obj,
            'gt': gt,
            'sts': sts,
            'sts_col': sts_col,
            'active': active,
            'detail_line': detail_line,
            'detail_color': detail_color,
        })
    extra = max(0, len(objects) - max_rows)
    return rows, extra


def _draw_table(
    canvas: np.ndarray,
    y_top: int,
    result: dict,
    rows: list[dict],
    extra_count: int,
    params: dict,
) -> None:
    w = canvas.shape[1]
    wide = w >= 1200
    scale = 0.43 if wide else 0.36
    row_h = 22 if wide else 20
    sub_h = 18 if wide else 16

    cv2.rectangle(canvas, (0, y_top), (w - 1, y_top + 22), _BG_BAR, -1)
    cv2.line(canvas, (0, y_top), (w - 1, y_top), _BORDER_LINE, 1)
    _put_text(
        canvas,
        'TARGETS & DIAGNOSTICS (All detections: OK / BLOCKED / REJECTED)',
        (12, y_top + 16),
        scale=0.43 if wide else 0.39,
        color=(185, 205, 235),
    )

    y_hdr = y_top + 23
    cv2.rectangle(canvas, (0, y_hdr), (w - 1, y_hdr + 21), _BG_SUBBAR, -1)
    cv2.line(canvas, (0, y_hdr + 21), (w - 1, y_hdr + 21), _BORDER_LINE, 1)

    if wide:
        cols = (
            ('ID', 14), ('STS', 58), ('SRC/CLS', 112), ('POS (X,Y,Z) m', 260),
            ('H_GND', 468), ('YAW', 548), ('TILT', 632), ('EXTENT(mm)', 712),
            ('FILL', 832), ('SUP', 902), ('RMS', 972), ('CLR', 1042), ('COLOR', 1110),
        )
    else:
        cols = (
            ('ID', 10), ('STS', 44), ('SRC/CLS', 84), ('POS(X,Y,Z)m', 186),
            ('H_GND', 346), ('YAW', 410), ('TILT', 474), ('EXTENT', 532),
            ('FILL', 626), ('SUP', 678), ('RMS', 730), ('CLR', 782),
        )

    for title, cx in cols:
        _put_text(canvas, title, (cx, y_hdr + 15), scale=scale, color=_CLR_DIM)

    y = y_hdr + 22
    if not rows:
        _put_text(canvas, 'NO DETECTIONS IN CURRENT FRAME', (16, y + 26), scale=0.46, color=_CLR_DIM)
        return

    for r_i, item in enumerate(rows):
        idx = item['idx']
        obj = item['obj']
        gt = item['gt']
        row_bg = _BG_ROW_EVEN if r_i % 2 == 0 else _BG_ROW_ODD
        block_h = row_h + (sub_h if item['detail_line'] else 0)
        cv2.rectangle(canvas, (0, y), (w - 1, y + block_h - 1), row_bg, -1)

        base_col = _CLR_TEXT if item['active'] else (195, 198, 208)
        ty = y + (15 if wide else 14)

        _put_text(canvas, f"#{idx}", (cols[0][1], ty), scale=scale, color=base_col)
        _put_text(canvas, item['sts'], (cols[1][1], ty), scale=scale, color=item['sts_col'], thickness=1)

        if gt is not None:
            short_lbl = _SHORT_LABEL_MAP.get(gt['label'], str(gt['label'])[:6])
            src_prefix = 'D:' if obj.get('proposal_source') == 'depth' else ''
            src_txt = f"{src_prefix}st={gt['state']}({short_lbl})"
        else:
            src_prefix = 'D:' if obj.get('proposal_source') == 'depth' else ''
            src_txt = f"{src_prefix}{obj.get('class_name', '?')}({float(obj.get('score', 0.0)):.2f})"
        _put_text(canvas, src_txt, (cols[2][1], ty), scale=scale, color=base_col)

        if obj.get('center_mm') is not None:
            cx_m, cy_m, cz_m = (float(v) / 1000.0 for v in obj['center_mm'])
            pos_txt = f"{cx_m:+.3f},{cy_m:+.3f},{cz_m:.2f}" if not wide else f"{cx_m:+.3f},{cy_m:+.3f},{cz_m:.3f}"
        else:
            pos_txt = '-'
        _put_text(canvas, pos_txt, (cols[3][1], ty), scale=scale, color=base_col)

        h_mm = obj.get('height_above_ground_mm')
        if h_mm is not None:
            h_f = float(h_mm)
            h_bad = h_f < float(params['ground_min_height_mm']) or (
                float(params['max_ground_height_mm']) > 0 and h_f > float(params['max_ground_height_mm'])
            )
            h_txt = f"{h_f:.0f}mm" + ('!' if h_bad else '')
            h_col = _CLR_ALERT if h_bad else base_col
        else:
            h_txt, h_col = '-', _CLR_DIM
        _put_text(canvas, h_txt, (cols[4][1], ty), scale=scale, color=h_col)

        if item['active']:
            yaw_rad = gt['yaw_rad'] if gt is not None else obj.get('output_yaw_rad', obj.get('yaw_rad'))
            yaw_txt = f"{math.degrees(float(yaw_rad)):+.1f}d" if yaw_rad is not None else '-'
        else:
            yaw_txt = '-'
        _put_text(canvas, yaw_txt, (cols[5][1], ty), scale=scale, color=base_col)

        tilt = obj.get('tilt_deg')
        if tilt is not None:
            t_f = float(tilt)
            t_bad = t_f > float(params['max_top_tilt_deg'])
            t_txt = f"{t_f:.1f}d" + ('!' if t_bad else '')
            t_col = _CLR_ALERT if t_bad else base_col
        else:
            t_txt, t_col = '-', _CLR_DIM
        _put_text(canvas, t_txt, (cols[6][1], ty), scale=scale, color=t_col)

        ext = obj.get('extent_mm')
        if ext and len(ext) == 2:
            l_mm, s_mm = float(ext[0]), float(ext[1])
            asp = l_mm / max(1e-6, s_mm)
            e_bad = (
                s_mm < float(params['min_top_extent_mm'])
                or l_mm > float(params['max_top_extent_mm'])
                or asp > float(params['max_top_aspect_ratio'])
            )
            e_txt = f"{l_mm:.0f}x{s_mm:.0f}" + ('!' if e_bad else '')
            e_col = _CLR_ALERT if e_bad else base_col
        else:
            e_txt, e_col = '-', _CLR_DIM
        _put_text(canvas, e_txt, (cols[7][1], ty), scale=scale, color=e_col)

        fill = obj.get('fill_ratio')
        if fill is not None:
            f_f = float(fill)
            f_bad = f_f < float(params['min_top_fill_ratio'])
            f_txt = f"{f_f:.2f}" + ('!' if f_bad else '')
            f_col = _CLR_ALERT if f_bad else base_col
        else:
            f_txt, f_col = '-', _CLR_DIM
        _put_text(canvas, f_txt, (cols[8][1], ty), scale=scale, color=f_col)

        sup = obj.get('center_support_ratio')
        if sup is not None:
            s_f = float(sup)
            s_bad = s_f < float(params['min_center_support_ratio'])
            s_txt = f"{s_f:.2f}" + ('!' if s_bad else '')
            s_col = _CLR_ALERT if s_bad else base_col
        else:
            s_txt, s_col = '-', _CLR_DIM
        _put_text(canvas, s_txt, (cols[9][1], ty), scale=scale, color=s_col)

        rms = obj.get('edge_rms_mm')
        if rms is not None:
            r_f = float(rms)
            r_bad = r_f > float(params['fixed_fit_max_residual_mm'])
            r_txt = f"{r_f:.1f}" + ('!' if r_bad else '')
            r_col = _CLR_ALERT if r_bad else base_col
        else:
            r_txt, r_col = '-', _CLR_DIM
        _put_text(canvas, r_txt, (cols[10][1], ty), scale=scale, color=r_col)

        clr = obj.get('clearance_obstacle_ratio')
        if clr is not None:
            c_f = float(clr)
            max_clr = float(params['clearance_max_obstacle_ratio'])
            c_bad = c_f > max_clr
            pct_str = f"{c_f * 100.0:.1f}%" if (c_bad and c_f < 0.0995) else f"{c_f * 100.0:.0f}%"
            c_txt = pct_str + ('!' if c_bad else '')
            c_col = _CLR_ALERT if c_bad else base_col
        else:
            c_txt, c_col = '-', _CLR_DIM
        _put_text(canvas, c_txt, (cols[11][1], ty), scale=scale, color=c_col)

        if wide:
            clr_col = _CLR_TEXT if obj.get('color_layout', 'unknown') != 'unknown' else (120, 195, 240)
            _put_text(canvas, _format_color_cell(obj, compact=False), (cols[12][1], ty), scale=scale, color=clr_col)

        if item['detail_line']:
            _put_text(canvas, item['detail_line'], (cols[0][1], y + row_h + 11), scale=scale, color=item['detail_color'])

        y += block_h
        cv2.line(canvas, (0, y - 1), (w - 1, y - 1), (36, 40, 48), 1)

    if extra_count > 0:
        _put_text(canvas, f"... +{extra_count} more detections", (16, y + 15), scale=scale, color=_CLR_DIM)


def render_arm_result(
    result: dict,
    stats: dict,
    overlay: bool = True,
    depth_visible: bool = True,
    continuous: bool = False,
    capturing: bool = False,
    show_fit: bool = True,
    notice: tuple[str, tuple[int, int, int]] | None = None,
) -> np.ndarray:
    """渲染新版 2x1 调试画面：顶部状态栏 + 彩图/深度双视口 + 底部全量诊断表格 + 页脚。"""
    image, depth_image = _render_image_pair(result, overlay=overlay, depth_visible=depth_visible, show_fit=show_fit)
    img_h, img_w = image.shape[:2]

    outer_pad = 8
    panel_gap = 16
    top_h = 36
    subbar_h = 24
    mid_gap = 10
    footer_h = 30

    depth_w = depth_image.shape[1] if depth_image is not None else 0
    img_block_w = img_w + (panel_gap + depth_w if depth_image is not None else 0)
    canvas_w = max(outer_pad * 2 + img_block_w, 864)

    scene = result.get('scene') or {}
    objects = result.get('objects') or []
    targets = scene.get('targets') or []
    matched = _match_targets(objects, targets)
    params = _resolve_params(scene)
    rows, extra_count = _table_rows_plan(objects, matched, params)

    wide = canvas_w >= 1200
    row_h = 22 if wide else 20
    sub_h = 18 if wide else 16
    rows_h = sum(row_h + (sub_h if r['detail_line'] else 0) for r in rows)
    if extra_count > 0:
        rows_h += 20
    if not rows:
        rows_h = 40
    min_body_h = 144 if img_h >= 400 else 110
    table_h = 23 + 22 + max(min_body_h, rows_h + 6)
    canvas_h = top_h + subbar_h + img_h + mid_gap + table_h + footer_h

    canvas = np.full((canvas_h, canvas_w, 3), _BG_CANVAS, dtype=np.uint8)
    _draw_top_bar(canvas, result, stats or {}, continuous=continuous, capturing=capturing, top_h=top_h)

    x_left = (canvas_w - img_block_w) // 2 if canvas_w > outer_pad * 2 + img_block_w else outer_pad
    y_sub = top_h
    y_img = top_h + subbar_h

    # 左图标题栏与图像
    cv2.rectangle(canvas, (x_left, y_sub), (x_left + img_w - 1, y_img - 1), _BG_SUBBAR, -1)
    rgb_hdr = f"RGB (Rectified) - YOLO / Color / Yaw [M:{'ON' if overlay else 'OFF'} G:{'ON' if show_fit else 'OFF'}]"
    _put_text(canvas, rgb_hdr, (x_left + 8, y_sub + 17), scale=0.41 if img_w >= 640 else 0.35, color=_CLR_TEXT)
    canvas[y_img:y_img + img_h, x_left:x_left + img_w] = image

    # 右图标题栏与深度图
    if depth_image is not None:
        x_right = x_left + img_w + panel_gap
        dh, dw = depth_image.shape[:2]
        cv2.rectangle(canvas, (x_right, y_sub), (x_right + dw - 1, y_img - 1), _BG_SUBBAR, -1)
        dep_hdr = (
            'DEPTH (0-2000mm) - Top Contour (yel) / Obs Rect (dash) / 3D Fit (cyan)'
            if show_fit
            else 'DEPTH (0-2000mm) - Top Contour (yel) [Fit:OFF]'
        )
        _put_text(canvas, dep_hdr, (x_right + 8, y_sub + 17), scale=0.41 if dw >= 640 else 0.35, color=_CLR_TEXT)
        canvas[y_img:y_img + dh, x_right:x_right + dw] = depth_image

    _draw_table(canvas, y_img + img_h + mid_gap, result, rows, extra_count, params)
    _draw_footer(canvas, scene, footer_h)
    if notice is not None and notice[0]:
        msg, color = notice
        banner_h = 26
        by0 = y_img + 6
        bx0 = x_left + 8
        bx1 = min(canvas_w - 8, x_left + img_block_w - 8)
        cv2.rectangle(canvas, (bx0, by0), (bx1, by0 + banner_h), (20, 24, 28), -1)
        cv2.rectangle(canvas, (bx0, by0), (bx1, by0 + banner_h), color, 1)
        _put_text(canvas, msg[:120], (bx0 + 10, by0 + 18), scale=0.45 if wide else 0.38, color=color)
    return canvas

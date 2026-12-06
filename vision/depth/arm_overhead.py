"""俯视机械臂视觉纯几何管线：多帧中值滤波、地面拟合、塔顶上表面中心提取与左右划分。

用大白话说
    相机在上方俯视时，先利用背景像素算出地面所在平面，再对每个检测框只保留
    最上方那层平面内点并做边界腐蚀与最小外接矩形拟合，从而消掉阴影缺边与
    边缘飞点偏移，最终把左右塔顶上表面中心与地面左右物块整理成米制坐标结果。

架构边界
    只依赖 numpy、opencv-python 与 vision.depth 内部原语；
    不 import ROS、不 import vision.yolo、不读写文件，可完全离线 pytest。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Sequence

import cv2
import numpy as np

from .primitives import MIN_PLANE_POINTS, backproject, fit_plane_ransac, voxel_downsample
from .types import Intrinsics

DEFAULT_GROUND_STATE_MAPPING: dict[str, int] = {
    "absent": 0,
    "unknown": 0,
    "top_red_only": 1,
    "top_blue_only": 2,
    "top_split_red_left": 3,
    "top_split_blue_left": 4,
    "top_split_red_up": 5,
    "top_split_blue_up": 6,
    "block_red": 7,
    "block_blue": 8,
}


@dataclass(frozen=True)
class OverheadParams:
    """俯视多帧融合、上表面中心定位与塔顶/地面分离参数（算法内部统一毫米）。"""

    min_burst_valid_ratio: float = 0.5
    min_depth_mm: float = 150.0
    max_depth_mm: float = 4000.0

    ground_stride: int = 4
    ground_leaf_mm: float = 15.0
    ground_thresh_mm: float = 12.0
    ground_iters: int = 120
    ground_min_points: int = 200
    ground_min_inlier_ratio: float = 0.35
    ground_min_nz: float = 0.5
    nominal_ground_z_mm: float = 0.0
    nominal_ground_normal: tuple[float, float, float] = (0.0, 0.0, -1.0)
    max_object_z_mm: float = 2000.0
    box_dilate_px: int = 10

    dedup_box_iou: float = 0.55
    dedup_box_contain: float = 0.65

    min_object_height_mm: float = 60.0
    top_slab_mm: float = 30.0
    erode_px: int = 1
    leaf_mm: float = 4.0
    plane_thresh_mm: float = 6.0
    plane_iters: int = 200
    min_top_points: int = 60
    max_top_tilt_deg: float = 18.0
    max_planes: int = 3
    plane_conflict_height_mm: float = 40.0
    min_top_extent_mm: float = 120.0
    max_top_extent_mm: float = 430.0
    max_top_aspect_ratio: float = 1.65
    min_top_fill_ratio: float = 0.68
    center_support_radius_mm: float = 25.0
    min_center_support_ratio: float = 0.50
    seed: int = 0

    top_nominal_mm: float = 200.0
    block_nominal_mm: float = 350.0
    size_split_mm: float = 275.0

    ground_min_height_mm: float = 80.0
    tower_min_height_mm: float = 400.0
    x_split_mm: float = 0.0
    dedup_xy_mm: float = 130.0
    depth_gap_fallback_mm: float = 200.0

    def validate(self) -> None:
        """拒绝非法或量纲错误的参数。"""
        if not 0.0 < self.min_burst_valid_ratio <= 1.0:
            raise ValueError("min_burst_valid_ratio must be in (0, 1]")
        if self.min_depth_mm <= 0 or self.max_depth_mm <= self.min_depth_mm:
            raise ValueError("invalid min_depth_mm / max_depth_mm")
        if self.ground_stride < 1 or self.ground_iters < 1 or self.plane_iters < 1:
            raise ValueError("stride and iterations must be >= 1")
        if self.leaf_mm <= 0 or self.plane_thresh_mm <= 0 or self.top_slab_mm <= 0:
            raise ValueError("leaf_mm, plane_thresh_mm, top_slab_mm must be positive")
        if self.min_top_points < MIN_PLANE_POINTS or self.ground_min_points < MIN_PLANE_POINTS:
            raise ValueError("min point thresholds must be >= 3")
        if not 0.0 < self.max_top_tilt_deg < 90.0:
            raise ValueError("max_top_tilt_deg must be in (0, 90)")
        if self.max_planes < 1:
            raise ValueError("max_planes must be >= 1")
        if self.erode_px < 0 or self.box_dilate_px < 0 or self.seed < 0:
            raise ValueError("erode_px, box_dilate_px, seed must be >= 0")
        if self.tower_min_height_mm <= self.ground_min_height_mm:
            raise ValueError("tower_min_height_mm must exceed ground_min_height_mm")
        if not math.isfinite(self.nominal_ground_z_mm) or self.nominal_ground_z_mm < 0:
            raise ValueError("nominal_ground_z_mm must be >= 0")
        normal_arr = np.asarray(self.nominal_ground_normal, dtype=np.float64)
        if normal_arr.shape != (3,) or not np.isfinite(normal_arr).all():
            raise ValueError("nominal_ground_normal must be a finite 3-vector")
        norm = float(np.linalg.norm(normal_arr))
        if norm <= 1e-6 or abs(float(normal_arr[2]) / norm) < self.ground_min_nz:
            raise ValueError("nominal_ground_normal must be non-zero and roughly vertical")
        if not math.isfinite(self.max_object_z_mm) or self.max_object_z_mm <= self.min_depth_mm:
            raise ValueError("max_object_z_mm must exceed min_depth_mm")
        if not 0.0 < self.dedup_box_iou <= 1.0 or not 0.0 < self.dedup_box_contain <= 1.0:
            raise ValueError("dedup_box_iou and dedup_box_contain must be in (0, 1]")
        if self.min_top_extent_mm <= 0 or self.max_top_extent_mm <= self.min_top_extent_mm:
            raise ValueError("invalid min_top_extent_mm / max_top_extent_mm")
        if self.max_top_aspect_ratio < 1.0:
            raise ValueError("max_top_aspect_ratio must be >= 1.0")
        if not 0.0 < self.min_top_fill_ratio <= 1.0:
            raise ValueError("min_top_fill_ratio must be in (0, 1]")
        if self.center_support_radius_mm <= 0 or not 0.0 <= self.min_center_support_ratio <= 1.0:
            raise ValueError("invalid center support parameters")
        if self.plane_conflict_height_mm < 0 or self.dedup_xy_mm < 0:
            raise ValueError("plane_conflict_height_mm and dedup_xy_mm must be >= 0")


@dataclass(frozen=True)
class GroundPlane:
    """背景地面平面方程 ``normal @ p + d_mm = 0``，法向固定朝相机侧。"""

    normal: np.ndarray
    d_mm: float
    inlier_ratio: float
    source: str


def temporal_median_depth(
    depths: Sequence[np.ndarray],
    min_valid_ratio: float = 0.5,
    min_depth_mm: float = 150.0,
    max_depth_mm: float = 4000.0,
) -> np.ndarray:
    """对静止连拍的多帧深度图做逐像素有效时间中值滤波，返回 uint16 毫米图。

    只在至少 ``ceil(N * min_valid_ratio)`` 帧都有效的像素位置保留中值，
    可以消除单帧随机抖动以及边缘偶发的深度飞点。
    """
    if not depths:
        raise ValueError("depths must not be empty")
    stack = np.stack([np.asarray(d, dtype=np.uint16) for d in depths], axis=0)
    if stack.ndim != 3:
        raise ValueError(f"expected (N, H, W) depth frames, got {stack.shape}")

    lo = max(1, int(math.ceil(min_depth_mm)))
    hi = min(65534, int(math.floor(max_depth_mm)))
    valid = (stack >= lo) & (stack <= hi)
    if stack.shape[0] == 1:
        return np.where(valid[0], stack[0], 0).astype(np.uint16)

    n_frames = stack.shape[0]
    req = max(1, int(math.ceil(n_frames * min_valid_ratio)))
    cnt = np.count_nonzero(valid, axis=0)

    # 无效像素填 65535 排到轴末尾，有效像素紧凑落在前 cnt[y, x] 个槽位。
    sentinel = 65535
    work = np.where(valid, stack, sentinel)
    sorted_vals = np.sort(work, axis=0)

    safe_cnt = np.maximum(cnt, 1)
    idx_hi = np.clip(safe_cnt // 2, 0, n_frames - 1)
    idx_lo = np.clip((safe_cnt - 1) // 2, 0, n_frames - 1)
    val_hi = np.take_along_axis(sorted_vals, idx_hi[None, ...], axis=0)[0].astype(np.float32)
    val_lo = np.take_along_axis(sorted_vals, idx_lo[None, ...], axis=0)[0].astype(np.float32)
    med = np.round(0.5 * (val_lo + val_hi)).astype(np.uint16)
    return np.where(cnt >= req, med, 0).astype(np.uint16)


def _box_area(box: Sequence[int]) -> float:
    return float(max(0, box[2] - box[0]) * max(0, box[3] - box[1]))


def _box_intersection(a: Sequence[int], b: Sequence[int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    return float(iw * ih)


def _box_iou(a: Sequence[int], b: Sequence[int]) -> float:
    inter = _box_intersection(a, b)
    if inter <= 0:
        return 0.0
    union = _box_area(a) + _box_area(b) - inter
    return float(inter / max(1e-6, union))


def _box_containment(a: Sequence[int], b: Sequence[int]) -> float:
    """计算两框包含度 inter_area / min(area_a, area_b)，用于拦截嵌套重框。"""
    inter = _box_intersection(a, b)
    if inter <= 0:
        return 0.0
    min_area = min(_box_area(a), _box_area(b))
    return float(inter / max(1e-6, min_area))


def _prefer_box(a: dict, b: dict, contain_thresh: float) -> dict:
    """重叠/嵌套两框冲突时选择保留框：合理分数差内优先保留完整包含物体的大框。"""
    sa, sb = float(a.get("score", 0.0)), float(b.get("score", 0.0))
    aa, ab = _box_area(a["bbox_xyxy"]), _box_area(b["bbox_xyxy"])
    contain = _box_containment(a["bbox_xyxy"], b["bbox_xyxy"])
    if contain >= contain_thresh and max(aa, ab) >= 1.25 * max(1.0, min(aa, ab)):
        big, small = (a, b) if aa >= ab else (b, a)
        s_big, s_small = float(big.get("score", 0.0)), float(small.get("score", 0.0))
        area_ratio = max(aa, ab) / max(1.0, min(aa, ab))
        if s_big >= s_small - 0.20 and area_ratio <= 4.0:
            return big
    return a if sa >= sb else b


def suppress_overhead_overlaps(
    detections: Sequence[dict],
    iou_thresh: float = 0.55,
    contain_thresh: float = 0.65,
) -> list[dict]:
    """俯视专用跨类去重（IoU + 包含度抑制），消除通用权重同物嵌套框。"""
    if len(detections) <= 1:
        return [dict(d) for d in detections]

    # 按得分与面积综合降序遍历，并用 _prefer_box 保持配对优选一致。
    ordered = sorted(
        (dict(d) for d in detections),
        key=lambda d: (-float(d.get("score", 0.0)), -_box_area(d["bbox_xyxy"])),
    )
    kept: list[dict] = []
    for cand in ordered:
        cand_box = cand["bbox_xyxy"]
        replaced = False
        drop_cand = False
        for i, existing in enumerate(kept):
            ex_box = existing["bbox_xyxy"]
            if _box_iou(cand_box, ex_box) >= iou_thresh or _box_containment(cand_box, ex_box) >= contain_thresh:
                winner = _prefer_box(existing, cand, contain_thresh)
                if winner is cand:
                    kept[i] = cand
                    replaced = True
                else:
                    drop_cand = True
                break
        if not drop_cand and not replaced:
            kept.append(cand)
    kept.sort(key=lambda d: -float(d.get("score", 0.0)))
    return kept


def merge_burst_detections(
    frames_detections: Sequence[Sequence[dict]],
    iou_thresh: float = 0.45,
    suppress_iou_thresh: float = 0.55,
    contain_thresh: float = 0.65,
) -> list[dict]:
    """跨连拍多帧按 IoU 聚合检测框，取中位框坐标并做俯视跨类包含度去重。"""
    n_frames = len(frames_detections)
    if n_frames == 0:
        return []
    if n_frames == 1:
        return suppress_overhead_overlaps(
            frames_detections[0], iou_thresh=suppress_iou_thresh, contain_thresh=contain_thresh
        )

    clusters: list[dict] = []
    for frame_idx, dets in enumerate(frames_detections):
        used_clusters: set[int] = set()
        for det in sorted(dets, key=lambda d: -float(d["score"])):
            box = tuple(int(v) for v in det["bbox_xyxy"])
            best_idx, best_iou = -1, iou_thresh
            for ci, cluster in enumerate(clusters):
                if ci in used_clusters:
                    continue
                score_iou = _box_iou(box, cluster["ref_box"])
                if score_iou >= best_iou:
                    best_iou = score_iou
                    best_idx = ci
            if best_idx < 0:
                clusters.append({
                    "ref_box": box,
                    "boxes": [box],
                    "scores": [float(det["score"])],
                    "classes": [(int(det["class_id"]), str(det["class_name"]))],
                    "frames": {frame_idx},
                })
                used_clusters.add(len(clusters) - 1)
            else:
                c = clusters[best_idx]
                c["boxes"].append(box)
                c["scores"].append(float(det["score"]))
                c["classes"].append((int(det["class_id"]), str(det["class_name"])))
                c["frames"].add(frame_idx)
                arr = np.median(np.asarray(c["boxes"], dtype=np.float64), axis=0)
                c["ref_box"] = tuple(int(round(v)) for v in arr)
                used_clusters.add(best_idx)

    min_hits = max(1, (n_frames + 1) // 2)
    merged: list[dict] = []
    for c in clusters:
        if len(c["frames"]) < min_hits:
            continue
        med_box = [int(round(v)) for v in np.median(np.asarray(c["boxes"], dtype=np.float64), axis=0)]
        # 取出现次数最多的类别，平局时取首帧。
        class_counts: dict[tuple[int, str], int] = {}
        for pair in c["classes"]:
            class_counts[pair] = class_counts.get(pair, 0) + 1
        best_cls = max(class_counts.items(), key=lambda kv: kv[1])[0]
        merged.append({
            "bbox_xyxy": med_box,
            "class_id": best_cls[0],
            "class_name": best_cls[1],
            "score": float(np.median(c["scores"])),
        })
    return suppress_overhead_overlaps(
        merged, iou_thresh=suppress_iou_thresh, contain_thresh=contain_thresh
    )


def _nominal_ground_unit(params: OverheadParams) -> np.ndarray:
    """归一化标称地面法向，固定朝向相机侧（nz < 0）。"""
    n = np.asarray(params.nominal_ground_normal, dtype=np.float64)
    n = n / np.linalg.norm(n)
    if n[2] > 0:
        n = -n
    return n


def estimate_ground_plane(
    depth_mm: np.ndarray,
    intrinsics: Intrinsics,
    excluded_boxes: Sequence[Sequence[int]],
    valid_mask: np.ndarray | None = None,
    params: OverheadParams | None = None,
) -> GroundPlane | None:
    """屏蔽所有检测框区域后，用 RANSAC 从背景深度拟合俯视地面平面。"""
    params = params or OverheadParams()
    params.validate()
    if depth_mm.ndim != 2 or depth_mm.dtype != np.uint16:
        raise ValueError("depth_mm must be uint16 (H, W)")
    h, w = depth_mm.shape
    if (intrinsics.width, intrinsics.height) != (w, h):
        raise ValueError("depth_mm and intrinsics size mismatch")

    bg_mask = np.ones((h, w), dtype=bool)
    if valid_mask is not None:
        bg_mask &= np.asarray(valid_mask, dtype=bool)
    pad = int(params.box_dilate_px)
    for box in excluded_boxes:
        x1, y1, x2, y2 = (int(v) for v in box)
        bx1 = max(0, x1 - pad)
        by1 = max(0, y1 - pad)
        bx2 = min(w, x2 + pad)
        by2 = min(h, y2 + pad)
        if bx2 > bx1 and by2 > by1:
            bg_mask[by1:by2, bx1:bx2] = False

    stride = int(params.ground_stride)
    sampled = np.zeros_like(depth_mm, dtype=np.uint16)
    sampled[::stride, ::stride] = np.where(bg_mask[::stride, ::stride], depth_mm[::stride, ::stride], 0)
    points, _ = backproject(sampled, intrinsics)
    if len(points) >= params.ground_min_points:
        down = voxel_downsample(points, params.ground_leaf_mm)
        if len(down) >= MIN_PLANE_POINTS:
            try:
                rng = np.random.default_rng(params.seed)
                normal, d_mm, _ = fit_plane_ransac(down, params.ground_thresh_mm, params.ground_iters, rng)
                centroid = down.mean(axis=0)
                if float(normal @ (-centroid)) < 0:
                    normal = -normal
                    d_mm = -d_mm
                inlier_ratio = float(np.mean(np.abs(points @ normal + d_mm) < params.ground_thresh_mm))
                if abs(float(normal[2])) >= params.ground_min_nz and inlier_ratio >= params.ground_min_inlier_ratio:
                    return GroundPlane(normal.astype(np.float64), float(d_mm), inlier_ratio, "ransac")
            except (ValueError, np.linalg.LinAlgError):
                pass

    if params.nominal_ground_z_mm > 0:
        nominal_n = _nominal_ground_unit(params)
        nominal_d = float(-nominal_n[2] * params.nominal_ground_z_mm)
        return GroundPlane(
            nominal_n,
            nominal_d,
            1.0,
            "nominal",
        )
    return None


def _keep_largest_component(mask_u8: np.ndarray) -> np.ndarray:
    """保留二值掩码中的最大连通域，剔除孤立噪点碎片。"""
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if n_labels <= 1:
        return mask_u8
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = 1 + int(np.argmax(areas))
    return np.where(labels == best, np.uint8(255), np.uint8(0))


def _plane_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """在平面内构造正交单位基 (e1, e2)，便于二维几何矩形拟合。"""
    unit = np.asarray(normal, dtype=np.float64)
    unit = unit / np.linalg.norm(unit)
    helper = np.eye(3)[int(np.argmin(np.abs(unit)))]
    e1 = np.cross(unit, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(unit, e1)
    return e1, e2


def measure_overhead_top(
    depth_mm: np.ndarray,
    intrinsics: Intrinsics,
    box: Sequence[int],
    valid_mask: np.ndarray | None = None,
    ground_plane: GroundPlane | None = None,
    params: OverheadParams | None = None,
) -> tuple[dict, np.ndarray]:
    """提取俯视框内最上方平面的精确 3D 几何中心、法向、离地高度和顶面掩码。

    相比直接取点云算术均值：
    1. 用顶层薄片 (top slab) 隔离地面与侧面；
    2. 对掩码做边界腐蚀与最大连通域保留，清除边缘飞点；
    3. 投影到拟合平面二维坐标系并用 ``cv2.minAreaRect`` 求几何矩形中心，
       消除透视采样密度偏差及局部孔洞导致的重心漂移。
    """
    params = params or OverheadParams()
    params.validate()
    h, w = depth_mm.shape
    x1, y1, x2, y2 = (int(v) for v in box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    empty_mask = np.zeros((h, w), dtype=np.uint8)
    if x2 <= x1 or y2 <= y1:
        return {"status": "no_plane", "reason": "empty_bbox"}, empty_mask

    roi_valid = np.zeros((h, w), dtype=bool)
    roi_valid[y1:y2, x1:x2] = True
    roi_valid &= (depth_mm > 0)
    if valid_mask is not None:
        roi_valid &= np.asarray(valid_mask, dtype=bool)

    clean = np.where(roi_valid, depth_mm, 0).astype(np.uint16)
    points, uv = backproject(clean, intrinsics)
    if len(points) < params.min_top_points:
        return {"status": "no_plane", "reason": "insufficient_points", "valid_points": int(len(points))}, empty_mask

    # 1. 按离地高度（或无地面平面时的深度接近度）截取顶部薄片，分离侧面与背景地面。
    if ground_plane is not None:
        heights = points @ ground_plane.normal + ground_plane.d_mm
        keep = heights >= params.min_object_height_mm
        if np.count_nonzero(keep) < params.min_top_points:
            return {"status": "no_plane", "reason": "below_min_object_height"}, empty_mask
        obj_pts = points[keep]
        obj_uv = uv[keep]
        obj_h = heights[keep]
        h_top = float(np.percentile(obj_h, 95))
        slab_keep = obj_h >= (h_top - params.top_slab_mm)
    else:
        in_range = points[:, 2] <= params.max_object_z_mm
        if np.count_nonzero(in_range) < params.min_top_points:
            return {"status": "no_plane", "reason": "beyond_max_object_z"}, empty_mask
        obj_pts = points[in_range]
        obj_uv = uv[in_range]
        z_top = float(np.percentile(obj_pts[:, 2], 5))
        slab_keep = obj_pts[:, 2] <= (z_top + params.top_slab_mm)

    slab_pts = obj_pts[slab_keep]
    slab_uv = obj_uv[slab_keep]
    if len(slab_pts) < params.min_top_points:
        return {"status": "no_plane", "reason": "insufficient_top_slab_points"}, empty_mask

    # 2. 二维掩码去边腐蚀 + 保留最大连通域，清除边缘飞点与背景碎片。
    local_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    local_mask[slab_uv[:, 1] - y1, slab_uv[:, 0] - x1] = 255
    local_mask = _keep_largest_component(local_mask)
    if params.erode_px > 0:
        ksize = 2 * int(params.erode_px) + 1
        kernel = np.ones((ksize, ksize), dtype=np.uint8)
        eroded = cv2.erode(local_mask, kernel, iterations=1)
        eroded = _keep_largest_component(eroded)
        if np.count_nonzero(eroded) >= params.min_top_points:
            local_mask = eroded

    sel_v, sel_u = np.nonzero(local_mask > 0)
    if len(sel_v) < params.min_top_points:
        return {"status": "no_plane", "reason": "insufficient_eroded_points"}, empty_mask

    gy = sel_v + y1
    gx = sel_u + x1
    sub_depth = np.zeros((h, w), dtype=np.uint16)
    sub_depth[gy, gx] = depth_mm[gy, gx]
    pts_top, uv_top = backproject(sub_depth, intrinsics)
    if len(pts_top) < params.min_top_points:
        return {"status": "no_plane", "reason": "insufficient_backprojected_points"}, empty_mask

    # 3. 顶面平面 RANSAC + SVD 精化。
    down = voxel_downsample(pts_top, params.leaf_mm)
    if len(down) < MIN_PLANE_POINTS:
        return {"status": "no_plane", "reason": "insufficient_downsampled_points"}, empty_mask
    try:
        rng = np.random.default_rng(params.seed)
        normal, d_mm, inliers = fit_plane_ransac(down, params.plane_thresh_mm, params.plane_iters, rng)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return {"status": "no_plane", "reason": str(exc)}, empty_mask

    if np.count_nonzero(inliers) < MIN_PLANE_POINTS:
        return {"status": "no_plane", "reason": "ransac_too_few_inliers"}, empty_mask

    inlier_mask = np.abs(pts_top @ normal + d_mm) < params.plane_thresh_mm
    pts_in = pts_top[inlier_mask].astype(np.float64)
    uv_in = uv_top[inlier_mask]
    if len(pts_in) < params.min_top_points:
        return {"status": "no_plane", "reason": "too_few_plane_inliers"}, empty_mask

    p0 = pts_in.mean(axis=0)
    _, singular, vt = np.linalg.svd(pts_in - p0, full_matrices=False)
    if len(singular) < 2 or singular[1] <= 1e-6:
        return {"status": "no_plane", "reason": "degenerate_plane"}, empty_mask
    normal = vt[-1]
    if float(normal @ (-p0)) < 0:
        normal = -normal
    d_final = float(-normal @ p0)

    # 校验上表面倾角（防止将竖直侧面误判成上表面）。
    ref_up = ground_plane.normal if ground_plane is not None else _nominal_ground_unit(params)
    cos_tilt = min(1.0, abs(float(normal @ ref_up)))
    tilt_deg = math.degrees(math.acos(cos_tilt))
    if tilt_deg > params.max_top_tilt_deg:
        return {
            "status": "no_plane",
            "reason": f"excessive_top_tilt_{tilt_deg:.1f}deg",
        }, empty_mask

    # 4. 在上表面平面二维坐标系拟合最小外接矩形几何中心。
    e1, e2 = _plane_basis(normal)
    centered = pts_in - p0
    xy_2d = np.column_stack((centered @ e1, centered @ e2)).astype(np.float32)
    (cx2d, cy2d), (rw, rh), angle_deg = cv2.minAreaRect(xy_2d)
    geom_center_mm = p0 + float(cx2d) * e1 + float(cy2d) * e2
    residual = np.abs(pts_in @ normal + d_final)
    height_above_ground = (
        float(geom_center_mm @ ground_plane.normal + ground_plane.d_mm)
        if ground_plane is not None
        else None
    )

    out_mask = np.zeros((h, w), dtype=np.uint8)
    out_mask[uv_in[:, 1], uv_in[:, 0]] = 255
    long_mm, short_mm = float(max(rw, rh)), float(min(rw, rh))

    return {
        "status": "ok",
        "reason": "ok",
        "center_mm": geom_center_mm.tolist(),
        "mean_centroid_mm": p0.tolist(),
        "normal": normal.tolist(),
        "height_above_ground_mm": height_above_ground,
        "extent_mm": [long_mm, short_mm],
        "rect_angle_deg": float(angle_deg),
        "tilt_deg": float(tilt_deg),
        "inlier_count": int(len(pts_in)),
        "residual_rms_mm": float(np.sqrt(np.mean(residual ** 2))),
    }, out_mask


def resolve_ground_state(
    physical_class: str,
    color_layout: str,
    mapping: dict[str, int] | None = None,
) -> tuple[int, str]:
    """把物理尺寸类别与俯视颜色排布映射为用户指定的状态编号。"""
    table = mapping or DEFAULT_GROUND_STATE_MAPPING
    if color_layout == "unknown":
        key = "unknown"
    elif color_layout.startswith("split_"):
        key = f"top_{color_layout}"
    elif color_layout == "red_only":
        key = "block_red" if physical_class == "block" else "top_red_only"
    elif color_layout == "blue_only":
        key = "block_blue" if physical_class == "block" else "top_blue_only"
    else:
        key = "unknown"

    if key in table:
        return int(table[key]), key
    if "unknown" in table:
        return int(table["unknown"]), f"unmapped:{key}"
    return 0, f"unmapped:{key}"


def _split_left_right(items: list[dict], x_split_mm: float) -> tuple[dict | None, dict | None]:
    """同一区域内按相机光学系 X 轴划分左右：2 个取小左大右；1 个按 x_split_mm 归侧。"""
    if not items:
        return None, None
    if len(items) == 1:
        item = items[0]
        x_mm = float(item["center_mm"][0])
        return (item, None) if x_mm < x_split_mm else (None, item)
    # 超过 2 个时按检测置信度优先保留 2 个，再按 X 从左到右排序。
    top_two = sorted(items, key=lambda d: -float(d.get("score", 0.0)))[:2]
    top_two.sort(key=lambda d: float(d["center_mm"][0]))
    return top_two[0], top_two[1]


def classify_overhead_scene(
    objects: Sequence[dict],
    params: OverheadParams | None = None,
    ground_state_mapping: dict[str, int] | None = None,
    has_ground_plane: bool = True,
) -> dict:
    """将测量并判色后的候选目标区分为左右塔顶与左右地面物块。

    每个输入元素需要包含：
        ``center_mm``, ``normal``, ``height_above_ground_mm``,
        ``extent_mm``, ``class_name``, ``score``, ``color_layout``。
    """
    params = params or OverheadParams()
    params.validate()
    mapping = ground_state_mapping or DEFAULT_GROUND_STATE_MAPPING

    valid_objs = [dict(obj) for obj in objects if obj.get("status") == "ok"]
    tower_candidates: list[dict] = []
    ground_candidates: list[dict] = []

    use_height = has_ground_plane and all(
        obj.get("height_above_ground_mm") is not None for obj in valid_objs
    )
    if not use_height and params.max_object_z_mm > 0:
        valid_objs = [
            obj for obj in valid_objs
            if float(obj["center_mm"][2]) <= params.max_object_z_mm
        ]
    if use_height:
        for obj in valid_objs:
            h_mm = float(obj["height_above_ground_mm"])
            if h_mm >= params.tower_min_height_mm:
                obj["role"] = "tower_top"
                tower_candidates.append(obj)
            elif h_mm >= params.ground_min_height_mm:
                obj["role"] = "ground_block"
                ground_candidates.append(obj)
    elif len(valid_objs) >= 2:
        zs = [float(obj["center_mm"][2]) for obj in valid_objs]
        z_min, z_max = min(zs), max(zs)
        if z_max - z_min >= params.depth_gap_fallback_mm:
            z_mid = 0.5 * (z_min + z_max)
            for obj in valid_objs:
                if float(obj["center_mm"][2]) <= z_mid:
                    obj["role"] = "tower_top"
                    tower_candidates.append(obj)
                else:
                    obj["role"] = "ground_block"
                    ground_candidates.append(obj)
        else:
            # 同一高度层时按尺寸/类别兜底：未建地面参考时默认优先识别为塔顶还是地面物块？
            # 通过 class_name 区分（top 优先归入地面/塔顶时需谨慎，无高度参考按颜色布局与尺寸区分）。
            for obj in valid_objs:
                if obj.get("class_name") == "top":
                    obj["role"] = "tower_top"
                    tower_candidates.append(obj)
                else:
                    obj["role"] = "ground_block"
                    ground_candidates.append(obj)
    elif len(valid_objs) == 1:
        obj = valid_objs[0]
        if obj.get("class_name") == "top":
            obj["role"] = "tower_top"
            tower_candidates.append(obj)
        else:
            obj["role"] = "ground_block"
            ground_candidates.append(obj)

    left_top, right_top = _split_left_right(tower_candidates, params.x_split_mm)
    left_block, right_block = _split_left_right(ground_candidates, params.x_split_mm)

    def _pack_top(obj: dict | None) -> dict:
        if obj is None:
            return {
                "valid": False,
                "center_m": [0.0, 0.0, 0.0],
                "normal": [0.0, 0.0, -1.0],
                "confidence": 0.0,
            }
        cx, cy, cz = (float(v) / 1000.0 for v in obj["center_mm"])
        nx, ny, nz = (float(v) for v in obj["normal"])
        return {
            "valid": True,
            "center_m": [cx, cy, cz],
            "normal": [nx, ny, nz],
            "confidence": float(obj.get("score", 0.0)),
            "height_above_ground_m": (
                None if obj.get("height_above_ground_mm") is None
                else float(obj["height_above_ground_mm"]) / 1000.0
            ),
            "extent_mm": obj.get("extent_mm"),
        }

    def _pack_block(obj: dict | None) -> dict:
        if obj is None:
            state_id = int(mapping.get("absent", 0))
            return {
                "valid": False,
                "state": state_id,
                "label": "absent",
                "center_m": [0.0, 0.0, 0.0],
                "physical_class": "none",
                "color_layout": "absent",
            }
        extent = obj.get("extent_mm") or [0.0, 0.0]
        mean_side = 0.5 * (float(extent[0]) + float(extent[1])) if extent[0] > 0 else 0.0
        layout = str(obj.get("color_layout") or "unknown")
        if layout.startswith("split_"):
            physical_class = "top"
        elif mean_side > 0:
            physical_class = "block" if mean_side > params.size_split_mm else "top"
        else:
            physical_class = str(obj.get("class_name") or "block")
        state_id, label = resolve_ground_state(physical_class, layout, mapping)
        cx, cy, cz = (float(v) / 1000.0 for v in obj["center_mm"])
        return {
            "valid": True,
            "state": state_id,
            "label": label,
            "center_m": [cx, cy, cz],
            "physical_class": physical_class,
            "color_layout": layout,
            "extent_mm": extent,
        }

    return {
        "left_top": _pack_top(left_top),
        "right_top": _pack_top(right_top),
        "left_block": _pack_block(left_block),
        "right_block": _pack_block(right_block),
        "params": asdict(params),
    }

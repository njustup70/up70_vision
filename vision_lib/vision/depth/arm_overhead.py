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

from .primitives import MIN_PLANE_POINTS, backproject, fit_plane_ransac, label_clusters, voxel_downsample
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


def _border_dead_mask(depth_mm: np.ndarray, valid_mask: np.ndarray | None) -> np.ndarray:
    """标记图像边界以及从边缘连通进来的无效深度黑带（如双目左缘盲区）。"""
    h, w = depth_mm.shape
    zero_u8 = (depth_mm == 0).astype(np.uint8)
    n_labels, labels = cv2.connectedComponents(zero_u8, connectivity=4)
    dead = np.zeros((h, w), dtype=bool)
    if n_labels > 1:
        edge_labels = (
            set(np.unique(labels[0, :]))
            | set(np.unique(labels[h - 1, :]))
            | set(np.unique(labels[:, 0]))
            | set(np.unique(labels[:, w - 1]))
        )
        edge_labels.discard(0)
        if edge_labels:
            dead |= np.isin(labels, list(edge_labels))
    if valid_mask is not None:
        dead |= ~np.asarray(valid_mask, dtype=bool)
    dead[0, :] = True
    dead[h - 1, :] = True
    dead[:, 0] = True
    dead[:, w - 1] = True
    return dead


def _center_support_ratio(
    center_mm: np.ndarray,
    normal: np.ndarray,
    d_final: float,
    intrinsics: Intrinsics,
    inlier_mask_img: np.ndarray,
    radius_mm: float,
) -> float:
    """检查几何中心周围接触圆盘内的平面内点覆盖率，避免中心落在大空洞或接缝。"""
    cz = float(center_mm[2])
    if cz <= 0 or radius_mm <= 0:
        return 0.0
    cu = intrinsics.fx * float(center_mm[0]) / cz + intrinsics.cx
    cv = intrinsics.fy * float(center_mm[1]) / cz + intrinsics.cy
    h, w = inlier_mask_img.shape
    if not (0.0 <= cu < w and 0.0 <= cv < h):
        return 0.0

    rx = max(1, int(math.ceil(radius_mm * intrinsics.fx / cz)) + 2)
    ry = max(1, int(math.ceil(radius_mm * intrinsics.fy / cz)) + 2)
    u_vals = np.arange(int(math.floor(cu)) - rx, int(math.ceil(cu)) + rx + 1, dtype=np.float64)
    v_vals = np.arange(int(math.floor(cv)) - ry, int(math.ceil(cv)) + ry + 1, dtype=np.float64)
    uu, vv = np.meshgrid(u_vals, v_vals)
    ray_x = (uu - intrinsics.cx) / intrinsics.fx
    ray_y = (vv - intrinsics.cy) / intrinsics.fy
    denom = ray_x * float(normal[0]) + ray_y * float(normal[1]) + float(normal[2])
    valid_ray = denom < -1e-6
    if not np.any(valid_ray):
        return 0.0

    t = np.zeros_like(denom)
    t[valid_ray] = -float(d_final) / denom[valid_ray]
    valid_ray &= (t > 0)
    dx = t * ray_x - float(center_mm[0])
    dy = t * ray_y - float(center_mm[1])
    dz = t - float(center_mm[2])
    in_disc = valid_ray & ((dx * dx + dy * dy + dz * dz) <= radius_mm * radius_mm)
    total_disc = int(np.count_nonzero(in_disc))
    if total_disc == 0:
        return 0.0

    iu = uu[in_disc].astype(np.int64)
    iv = vv[in_disc].astype(np.int64)
    inside = (iu >= 0) & (iu < w) & (iv >= 0) & (iv < h)
    if not np.any(inside):
        return 0.0
    supported = int(np.count_nonzero(inlier_mask_img[iv[inside], iu[inside]] > 0))
    return float(supported / total_disc)


def _evaluate_plane_candidate(
    pts_raw: np.ndarray,
    uv_raw: np.ndarray,
    box_roi: tuple[int, int, int, int],
    img_shape: tuple[int, int],
    intrinsics: Intrinsics,
    ref_up: np.ndarray,
    ground_plane: GroundPlane | None,
    dead_touch_roi: np.ndarray,
    params: OverheadParams,
) -> tuple[dict, np.ndarray | None]:
    """对单张剥离平面执行腐蚀/连通域净化、SVD 精化、倾角与三重可抓性门控。"""
    x1, y1, x2, y2 = box_roi
    h, w = img_shape
    local_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    local_mask[uv_raw[:, 1] - y1, uv_raw[:, 0] - x1] = 255
    local_mask = _keep_largest_component(local_mask)
    raw_local = local_mask.copy()

    if params.erode_px > 0:
        ksize = 2 * int(params.erode_px) + 1
        kernel = np.ones((ksize, ksize), dtype=np.uint8)
        eroded = cv2.erode(local_mask, kernel, iterations=1)
        eroded = _keep_largest_component(eroded)
        if np.count_nonzero(eroded) < params.min_top_points:
            return {"status": "rejected", "reason": "insufficient_eroded_points"}, None
        local_mask = eroded

    keep_px = local_mask[uv_raw[:, 1] - y1, uv_raw[:, 0] - x1] > 0
    pts_in = pts_raw[keep_px].astype(np.float64)
    uv_in = uv_raw[keep_px]
    if len(pts_in) < params.min_top_points:
        return {"status": "rejected", "reason": "too_few_plane_inliers"}, None

    p0 = pts_in.mean(axis=0)
    _, singular, vt = np.linalg.svd(pts_in - p0, full_matrices=False)
    if len(singular) < 2 or singular[1] <= 1e-6:
        return {"status": "rejected", "reason": "degenerate_plane"}, None
    normal = vt[-1]
    if float(normal @ (-p0)) < 0:
        normal = -normal
    d_final = float(-normal @ p0)

    cos_tilt = min(1.0, abs(float(normal @ ref_up)))
    tilt_deg = math.degrees(math.acos(cos_tilt))
    if tilt_deg > params.max_top_tilt_deg:
        return {
            "status": "rejected",
            "reason": f"excessive_top_tilt_{tilt_deg:.1f}deg",
            "tilt_deg": float(tilt_deg),
            "inlier_count": int(len(pts_in)),
        }, None

    # 平面二维外接矩形拟合 + 物理尺寸合理性门控
    e1, e2 = _plane_basis(normal)
    centered = pts_in - p0
    xy_2d = np.column_stack((centered @ e1, centered @ e2)).astype(np.float32)
    (cx2d, cy2d), (rw, rh), angle_deg = cv2.minAreaRect(xy_2d)
    geom_center_mm = p0 + float(cx2d) * e1 + float(cy2d) * e2
    long_mm, short_mm = float(max(rw, rh)), float(min(rw, rh))
    aspect = long_mm / max(1e-6, short_mm)
    if (
        short_mm < params.min_top_extent_mm
        or long_mm > params.max_top_extent_mm
        or aspect > params.max_top_aspect_ratio
    ):
        return {
            "status": "rejected",
            "reason": "invalid_extent",
            "extent_mm": [long_mm, short_mm],
            "tilt_deg": float(tilt_deg),
            "inlier_count": int(len(pts_in)),
        }, None

    # 填充率与图像边界/双目盲区裁剪校验
    pixel_areas = (
        (pts_in[:, 2] / intrinsics.fx)
        * (pts_in[:, 2] / intrinsics.fy)
        / max(0.2, abs(float(normal[2])))
    )
    step_mm = float(np.median(pts_in[:, 2])) / math.sqrt(intrinsics.fx * intrinsics.fy)
    rect_area = max(1e-6, (long_mm + step_mm) * (short_mm + step_mm))
    fill_ratio = min(1.0, float(np.sum(pixel_areas)) / rect_area)
    if fill_ratio < params.min_top_fill_ratio:
        return {
            "status": "rejected",
            "reason": "low_fill_ratio",
            "extent_mm": [long_mm, short_mm],
            "fill_ratio": float(fill_ratio),
            "tilt_deg": float(tilt_deg),
            "inlier_count": int(len(pts_in)),
        }, None

    touch_px = int(np.count_nonzero((raw_local > 0) & (dead_touch_roi > 0)))
    if touch_px >= 6:
        return {
            "status": "rejected",
            "reason": "clipped_by_border",
            "extent_mm": [long_mm, short_mm],
            "fill_ratio": float(fill_ratio),
            "tilt_deg": float(tilt_deg),
            "border_touch_px": touch_px,
            "inlier_count": int(len(pts_in)),
        }, None

    # 中心局部支撑校验
    out_mask = np.zeros((h, w), dtype=np.uint8)
    out_mask[uv_in[:, 1], uv_in[:, 0]] = 255
    support_ratio = _center_support_ratio(
        geom_center_mm, normal, d_final, intrinsics, out_mask, params.center_support_radius_mm
    )
    if support_ratio < params.min_center_support_ratio:
        return {
            "status": "rejected",
            "reason": "insufficient_center_support",
            "extent_mm": [long_mm, short_mm],
            "fill_ratio": float(fill_ratio),
            "center_support_ratio": float(support_ratio),
            "tilt_deg": float(tilt_deg),
            "inlier_count": int(len(pts_in)),
        }, None

    residual = np.abs(pts_in @ normal + d_final)
    height_above_ground = (
        float(geom_center_mm @ ground_plane.normal + ground_plane.d_mm)
        if ground_plane is not None
        else None
    )
    elev_mm = (
        height_above_ground
        if height_above_ground is not None
        else float(geom_center_mm @ ref_up)
    )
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
        "fill_ratio": float(fill_ratio),
        "center_support_ratio": float(support_ratio),
        "inlier_count": int(len(pts_in)),
        "residual_rms_mm": float(np.sqrt(np.mean(residual ** 2))),
        "_elev_mm": float(elev_mm),
    }, out_mask


def measure_overhead_top(
    depth_mm: np.ndarray,
    intrinsics: Intrinsics,
    box: Sequence[int],
    valid_mask: np.ndarray | None = None,
    ground_plane: GroundPlane | None = None,
    params: OverheadParams | None = None,
) -> tuple[dict, np.ndarray]:
    """提取俯视框内最上方水平平面的精确 3D 几何中心、法向、离地高度和顶面掩码。

    相比单层薄片硬拟合：
    1. 框内做最多 ``max_planes`` 轮 RANSAC 多平面剥离，隔离竖直侧面与背景；
    2. 对每张候选平面做边界腐蚀、连通域净化、SVD 精化与严格水平倾角校验；
    3. 对物理尺寸、矩形填充率/边界裁剪、中心局部支撑做三重门控，并拒绝同高冲突平面。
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

    # 1. 过滤地面与工作区深度上限之外的点云（不再拿薄片强切斜斜面）。
    if ground_plane is not None:
        heights = points @ ground_plane.normal + ground_plane.d_mm
        keep = heights >= params.min_object_height_mm
        if np.count_nonzero(keep) < params.min_top_points:
            return {"status": "no_plane", "reason": "below_min_object_height"}, empty_mask
        obj_pts = points[keep]
        obj_uv = uv[keep]
        ref_up = ground_plane.normal
        z_box_top = None
    else:
        in_range = points[:, 2] <= params.max_object_z_mm
        if np.count_nonzero(in_range) < params.min_top_points:
            return {"status": "no_plane", "reason": "beyond_max_object_z"}, empty_mask
        obj_pts = points[in_range]
        obj_uv = uv[in_range]
        ref_up = _nominal_ground_unit(params)
        z_box_top = float(np.percentile(obj_pts[:, 2], 5))

    dead = _border_dead_mask(depth_mm, valid_mask)
    dead_roi = dead[y1:y2, x1:x2].astype(np.uint8) * 255
    dead_touch_roi = cv2.dilate(dead_roi, np.ones((3, 3), dtype=np.uint8), iterations=1)

    # 2. 按连通前景簇分组后再做框内多平面 RANSAC 剥离，避免跨分离物体的“架桥斜平面”。
    roi_h, roi_w = y2 - y1, x2 - x1
    clusters_idx: list[np.ndarray] = []
    if ground_plane is not None:
        fg_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
        fg_mask[obj_uv[:, 1] - y1, obj_uv[:, 0] - x1] = 255
        n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
        lbl_per_pt = cc_labels[obj_uv[:, 1] - y1, obj_uv[:, 0] - x1]
        for lbl in range(1, n_cc):
            if int(cc_stats[lbl, cv2.CC_STAT_AREA]) >= params.min_top_points:
                clusters_idx.append(np.nonzero(lbl_per_pt == lbl)[0])
    else:
        roi_depth = np.zeros((roi_h, roi_w), dtype=np.uint16)
        roi_depth[obj_uv[:, 1] - y1, obj_uv[:, 0] - x1] = depth_mm[obj_uv[:, 1], obj_uv[:, 0]]
        cc_labels = label_clusters(roi_depth, jump_mm=max(60.0, params.top_slab_mm * 2.0))
        lbl_per_pt = cc_labels[obj_uv[:, 1] - y1, obj_uv[:, 0] - x1]
        uniq, counts = np.unique(lbl_per_pt, return_counts=True)
        for lbl, cnt in zip(uniq, counts):
            if int(lbl) > 0 and int(cnt) >= params.min_top_points:
                clusters_idx.append(np.nonzero(lbl_per_pt == lbl)[0])

    if not clusters_idx:
        clusters_idx = [np.arange(len(obj_pts))]

    rng = np.random.default_rng(params.seed)
    rounds = params.max_planes + (1 if ground_plane is None else 0)
    accepted: list[tuple[dict, np.ndarray]] = []
    rejected_tilts: list[float] = []
    rejected_geom: list[dict] = []

    for comp_idx in clusters_idx:
        comp_pts = obj_pts[comp_idx]
        comp_uv = obj_uv[comp_idx]
        remaining = np.arange(len(comp_pts))

        for _ in range(rounds):
            cloud = comp_pts[remaining]
            if len(cloud) < params.min_top_points:
                break
            down = voxel_downsample(cloud, params.leaf_mm)
            if len(down) < MIN_PLANE_POINTS:
                break
            try:
                normal, d_mm, inliers = fit_plane_ransac(down, params.plane_thresh_mm, params.plane_iters, rng)
            except (ValueError, np.linalg.LinAlgError):
                break
            if np.count_nonzero(inliers) < MIN_PLANE_POINTS:
                break

            local_mask_1d = np.abs(cloud @ normal + d_mm) < params.plane_thresh_mm
            selected_idx = remaining[local_mask_1d]
            remaining = remaining[~local_mask_1d]
            if len(selected_idx) < params.min_top_points:
                continue

            # 粗 SVD 精化后从当前连通簇重收集同一平面内点，避免先前剥离竖直面时吃掉共享棱边 1-2 行像素。
            pts_sel = comp_pts[selected_idx].astype(np.float64)
            p_sel = pts_sel.mean(axis=0)
            _, s_sel, vt_sel = np.linalg.svd(pts_sel - p_sel, full_matrices=False)
            if len(s_sel) < 2 or s_sel[1] <= 1e-6:
                continue
            n_sel = vt_sel[-1]
            if float(n_sel @ (-p_sel)) < 0:
                n_sel = -n_sel
            d_sel = float(-n_sel @ p_sel)

            recollect = np.abs(comp_pts @ n_sel + d_sel) < params.plane_thresh_mm
            pts_raw = comp_pts[recollect]
            uv_raw = comp_uv[recollect]
            if len(pts_raw) < params.min_top_points:
                continue

            cand, mask = _evaluate_plane_candidate(
                pts_raw, uv_raw, (x1, y1, x2, y2), (h, w),
                intrinsics, ref_up, ground_plane, dead_touch_roi, params,
            )
            if cand["status"] == "ok" and mask is not None:
                # 无地面参照时排除远低于框内最近前表面（即框内露出的地面/后景）的水平面。
                if z_box_top is not None and (float(cand["center_mm"][2]) - z_box_top) > 150.0:
                    rejected_geom.append({"status": "rejected", "reason": "below_foreground_top"})
                    continue
                accepted.append((cand, mask))
            else:
                reason = str(cand.get("reason", ""))
                if reason.startswith("excessive_top_tilt"):
                    rejected_tilts.append(float(cand.get("tilt_deg", 90.0)))
                else:
                    rejected_geom.append(cand)

    if len(accepted) >= 2:
        accepted.sort(
            key=lambda item: (
                -item[0]["_elev_mm"],
                item[0]["tilt_deg"],
                -item[0]["inlier_count"],
            )
        )
        best_cand, _ = accepted[0]
        runner_cand, _ = accepted[1]
        if (best_cand["_elev_mm"] - runner_cand["_elev_mm"]) <= params.plane_conflict_height_mm:
            return {
                "status": "no_plane",
                "reason": "ambiguous_planes",
                "candidate_count": len(accepted),
            }, empty_mask
        best_cand.pop("_elev_mm", None)
        return best_cand, accepted[0][1]

    if len(accepted) == 1:
        best_cand, best_mask = accepted[0]
        best_cand.pop("_elev_mm", None)
        return best_cand, best_mask

    if rejected_geom:
        diag = dict(rejected_geom[0])
        diag["status"] = "no_plane"
        return diag, empty_mask
    if rejected_tilts:
        min_tilt = min(rejected_tilts)
        return {
            "status": "no_plane",
            "reason": f"excessive_top_tilt_{min_tilt:.1f}deg",
            "tilt_deg": float(min_tilt),
        }, empty_mask
    return {"status": "no_plane", "reason": "no_valid_plane"}, empty_mask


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


def _select_left_right(
    items: list[dict], x_split_mm: float
) -> tuple[dict | None, dict | None, list[dict]]:
    """严格按 x_split_mm 划分为左桶与右桶并各自选出最佳 1 个，禁止将同侧多目标强拆成左右。"""
    left_bucket = [d for d in items if float(d["center_mm"][0]) < x_split_mm]
    right_bucket = [d for d in items if float(d["center_mm"][0]) >= x_split_mm]

    def _pick_best(bucket: list[dict]) -> tuple[dict | None, list[dict]]:
        if not bucket:
            return None, []
        ranked = sorted(
            bucket,
            key=lambda d: (
                float(d.get("score", 0.0)),
                int(d.get("inlier_count", 0)),
                -float(d.get("tilt_deg", 0.0)),
            ),
            reverse=True,
        )
        return ranked[0], ranked[1:]

    left_best, left_dropped = _pick_best(left_bucket)
    right_best, right_dropped = _pick_best(right_bucket)
    return left_best, right_best, left_dropped + right_dropped


def _split_left_right(items: list[dict], x_split_mm: float) -> tuple[dict | None, dict | None]:
    """同一区域内按 x_split_mm 严格划分左右，同侧多目标仅保留最佳 1 个。"""
    left_best, right_best, _ = _select_left_right(items, x_split_mm)
    return left_best, right_best


def _dedup_candidates_xy(
    indexed_objs: list[tuple[int, dict]],
    dedup_xy_mm: float,
    use_height: bool,
    conflict_height_mm: float,
) -> tuple[list[tuple[int, dict]], list[int]]:
    """按 3D 水平中心距聚簇去重，避免同物理物块同时占塔顶和地面双槽位。"""
    if dedup_xy_mm <= 0 or len(indexed_objs) <= 1:
        return indexed_objs, []

    n = len(indexed_objs)
    visited = [False] * n
    kept: list[tuple[int, dict]] = []
    dropped_indices: list[int] = []

    for start in range(n):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        cluster: list[tuple[int, dict]] = []
        while stack:
            cur = stack.pop()
            cluster.append(indexed_objs[cur])
            cx, cy = float(indexed_objs[cur][1]["center_mm"][0]), float(indexed_objs[cur][1]["center_mm"][1])
            for nxt in range(n):
                if visited[nxt]:
                    continue
                nx, ny = float(indexed_objs[nxt][1]["center_mm"][0]), float(indexed_objs[nxt][1]["center_mm"][1])
                if math.hypot(cx - nx, cy - ny) < dedup_xy_mm:
                    visited[nxt] = True
                    stack.append(nxt)

        if len(cluster) == 1:
            kept.append(cluster[0])
            continue

        def _elev(item: tuple[int, dict]) -> float:
            obj = item[1]
            if use_height and obj.get("height_above_ground_mm") is not None:
                return float(obj["height_above_ground_mm"])
            return -float(obj["center_mm"][2])

        max_elev = max(_elev(item) for item in cluster)
        top_tier = [item for item in cluster if _elev(item) >= max_elev - conflict_height_mm]
        winner = max(
            top_tier,
            key=lambda item: (
                float(item[1].get("fill_ratio", 1.0)),
                -float(item[1].get("tilt_deg", 0.0)),
                int(item[1].get("inlier_count", 0)),
                float(item[1].get("score", 0.0)),
            ),
        )
        kept.append(winner)
        for idx, _ in cluster:
            if idx != winner[0]:
                dropped_indices.append(idx)
    return kept, dropped_indices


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

    decisions = [
        {
            "role": None,
            "assigned_slot": None,
            "rejected_reason": (None if obj.get("status") == "ok" else obj.get("reason", "rejected")),
        }
        for obj in objects
    ]
    valid_objs = [(idx, dict(obj, _orig_idx=idx)) for idx, obj in enumerate(objects) if obj.get("status") == "ok"]
    tower_candidates: list[dict] = []
    ground_candidates: list[dict] = []

    use_height = has_ground_plane and all(
        obj.get("height_above_ground_mm") is not None for _, obj in valid_objs
    )
    if not use_height and params.max_object_z_mm > 0:
        filtered: list[tuple[int, dict]] = []
        for idx, obj in valid_objs:
            if float(obj["center_mm"][2]) <= params.max_object_z_mm:
                filtered.append((idx, obj))
            else:
                decisions[idx]["rejected_reason"] = "beyond_max_object_z"
        valid_objs = filtered

    valid_objs, dedup_dropped = _dedup_candidates_xy(
        valid_objs, params.dedup_xy_mm, use_height, params.plane_conflict_height_mm
    )
    for idx in dedup_dropped:
        decisions[idx]["rejected_reason"] = "dedup_3d_xy"

    if use_height:
        for idx, obj in valid_objs:
            h_mm = float(obj["height_above_ground_mm"])
            if h_mm >= params.tower_min_height_mm:
                obj["role"] = "tower_top"
                decisions[idx]["role"] = "tower_top"
                tower_candidates.append(obj)
            elif h_mm >= params.ground_min_height_mm:
                obj["role"] = "ground_block"
                decisions[idx]["role"] = "ground_block"
                ground_candidates.append(obj)
            else:
                decisions[idx]["rejected_reason"] = "below_ground_min_height"
    elif len(valid_objs) >= 2:
        zs = [float(obj["center_mm"][2]) for _, obj in valid_objs]
        z_min, z_max = min(zs), max(zs)
        if z_max - z_min >= params.depth_gap_fallback_mm:
            z_mid = 0.5 * (z_min + z_max)
            for idx, obj in valid_objs:
                role = "tower_top" if float(obj["center_mm"][2]) <= z_mid else "ground_block"
                obj["role"] = role
                decisions[idx]["role"] = role
                (tower_candidates if role == "tower_top" else ground_candidates).append(obj)
        else:
            for idx, obj in valid_objs:
                role = "tower_top" if obj.get("class_name") == "top" else "ground_block"
                obj["role"] = role
                decisions[idx]["role"] = role
                (tower_candidates if role == "tower_top" else ground_candidates).append(obj)
    elif len(valid_objs) == 1:
        idx, obj = valid_objs[0]
        role = "tower_top" if obj.get("class_name") == "top" else "ground_block"
        obj["role"] = role
        decisions[idx]["role"] = role
        (tower_candidates if role == "tower_top" else ground_candidates).append(obj)

    left_top, right_top, top_dropped = _select_left_right(tower_candidates, params.x_split_mm)
    left_block, right_block, blk_dropped = _select_left_right(ground_candidates, params.x_split_mm)

    for slot_name, chosen in (
        ("left_top", left_top),
        ("right_top", right_top),
        ("left_block", left_block),
        ("right_block", right_block),
    ):
        if chosen is not None:
            decisions[chosen["_orig_idx"]]["assigned_slot"] = slot_name
    for dropped in top_dropped + blk_dropped:
        decisions[dropped["_orig_idx"]]["rejected_reason"] = "same_side_conflict"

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
        "decisions": decisions,
        "params": asdict(params),
    }

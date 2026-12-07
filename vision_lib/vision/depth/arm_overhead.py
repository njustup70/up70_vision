"""俯视吸盘机械臂视觉纯几何管线：多帧滤波、地面拟合、固定正方形 L-Shape 偏航角与吸盘净空。

用大白话说
    相机从上方俯视时，先拟合地面平面，再从检测框内剥离水平顶面并投影到
    三维平面局部坐标，使用已知物理边长（200 mm / 350 mm）的固定正方形
    L-Shape 拟合求中心与边线角；对红蓝对半塔顶再结合色块朝向补全为
    [-pi, pi) 有向偏航角，最后检查吸盘上方净空并按从左到右整理输出。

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

DEFAULT_TARGET_STATE_MAPPING: dict[str, int] = {
    "unknown": 0,
    "top_red": 1,
    "top_blue": 2,
    "top_split": 3,
    "block_red": 4,
    "block_blue": 5,
}
DEFAULT_GROUND_STATE_MAPPING = DEFAULT_TARGET_STATE_MAPPING


@dataclass(frozen=True)
class OverheadParams:
    """俯视多帧融合、固定正方形 L-Shape 拟合与吸盘可抓性参数（内部统一毫米）。"""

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
    ground_band_mm: float = 90.0
    max_object_z_mm: float = 2000.0
    box_dilate_px: int = 10

    proposal_mode: str = "yolo_roi"
    region_grow_pad_px: int = 120
    depth_top_height_band_mm: tuple[float, float] = (155.0, 245.0)
    depth_block_height_band_mm: tuple[float, float] = (305.0, 395.0)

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
    use_fixed_square_fit: bool = True
    fixed_fit_max_residual_mm: float = 20.0
    inner_mask_scale: float = 0.70

    ground_min_height_mm: float = 80.0
    max_ground_height_mm: float = 450.0
    suction_clearance_radius_mm: float = 55.0
    suction_obstacle_margin_mm: float = 25.0
    clearance_max_obstacle_ratio: float = 0.08
    dedup_xy_mm: float = 130.0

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
        if not math.isfinite(self.nominal_ground_z_mm) or self.nominal_ground_z_mm < 0:
            raise ValueError("nominal_ground_z_mm must be >= 0")
        normal_arr = np.asarray(self.nominal_ground_normal, dtype=np.float64)
        if normal_arr.shape != (3,) or not np.isfinite(normal_arr).all():
            raise ValueError("nominal_ground_normal must be a finite 3-vector")
        norm = float(np.linalg.norm(normal_arr))
        if norm <= 1e-6 or abs(float(normal_arr[2]) / norm) < self.ground_min_nz:
            raise ValueError("nominal_ground_normal must be non-zero and roughly vertical")
        if self.ground_band_mm <= 0:
            raise ValueError("ground_band_mm must be positive")
        if not math.isfinite(self.max_object_z_mm) or self.max_object_z_mm <= self.min_depth_mm:
            raise ValueError("max_object_z_mm must exceed min_depth_mm")
        if self.proposal_mode not in ("yolo_roi", "hybrid", "depth_only"):
            raise ValueError("proposal_mode must be 'yolo_roi', 'hybrid', or 'depth_only'")
        if self.region_grow_pad_px < 0:
            raise ValueError("region_grow_pad_px must be >= 0")
        for band_name, band in (
            ("depth_top_height_band_mm", self.depth_top_height_band_mm),
            ("depth_block_height_band_mm", self.depth_block_height_band_mm),
        ):
            if len(band) != 2 or not (0.0 < float(band[0]) < float(band[1])):
                raise ValueError(f"{band_name} must be (lo, hi) with 0 < lo < hi")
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
        if self.fixed_fit_max_residual_mm <= 0:
            raise ValueError("fixed_fit_max_residual_mm must be positive")
        if not 0.2 <= self.inner_mask_scale <= 1.0:
            raise ValueError("inner_mask_scale must be in [0.2, 1.0]")
        if self.ground_min_height_mm < 0:
            raise ValueError("ground_min_height_mm must be >= 0")
        if self.max_ground_height_mm < 0 or (
            self.max_ground_height_mm > 0 and self.max_ground_height_mm <= self.ground_min_height_mm
        ):
            raise ValueError("max_ground_height_mm must be 0 or > ground_min_height_mm")
        if self.suction_clearance_radius_mm <= 0 or self.suction_obstacle_margin_mm <= 0:
            raise ValueError("suction clearance parameters must be positive")
        if not 0.0 <= self.clearance_max_obstacle_ratio <= 1.0:
            raise ValueError("clearance_max_obstacle_ratio must be in [0, 1]")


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
            box = tuple(int(round(float(v))) for v in det["bbox_xyxy"])
            det_score = float(det["score"])
            det_obb = det.get("obb_xyxyxyxy")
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
                    "scores": [det_score],
                    "classes": [(int(det["class_id"]), str(det["class_name"]))],
                    "frames": {frame_idx},
                    "obb": det_obb,
                    "obb_score": det_score if det_obb is not None else -1.0,
                })
                used_clusters.add(len(clusters) - 1)
            else:
                c = clusters[best_idx]
                c["boxes"].append(box)
                c["scores"].append(det_score)
                c["classes"].append((int(det["class_id"]), str(det["class_name"])))
                c["frames"].add(frame_idx)
                # 旋转框仅取簇内最高分单帧角点，避免正方形 90° 对称跳变时跨帧均值错位
                if det_obb is not None and (c.get("obb") is None or det_score > float(c.get("obb_score", -1.0))):
                    c["obb"] = det_obb
                    c["obb_score"] = det_score
                arr = np.median(np.asarray(c["boxes"], dtype=np.float64), axis=0)
                c["ref_box"] = tuple(int(round(v)) for v in arr)
                used_clusters.add(best_idx)

    min_hits = max(1, (n_frames + 1) // 2)
    merged: list[dict] = []
    for c in clusters:
        if len(c["frames"]) < min_hits:
            continue
        med_box = [int(round(v)) for v in np.median(np.asarray(c["boxes"], dtype=np.float64), axis=0)]
        class_counts: dict[tuple[int, str], int] = {}
        for pair in c["classes"]:
            class_counts[pair] = class_counts.get(pair, 0) + 1
        best_cls = max(class_counts.items(), key=lambda kv: kv[1])[0]
        row = {
            "bbox_xyxy": med_box,
            "class_id": best_cls[0],
            "class_name": best_cls[1],
            "score": float(np.median(c["scores"])),
        }
        if c.get("obb") is not None:
            row["obb_xyxyxyxy"] = c["obb"]
        merged.append(row)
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
    excluded_boxes: Sequence[Sequence[int]] = (),
    valid_mask: np.ndarray | None = None,
    params: OverheadParams | None = None,
) -> GroundPlane | None:
    """利用标称深度带/最远层 RANSAC 拟合俯视地面平面。"""
    params = params or OverheadParams()
    params.validate()
    if depth_mm.ndim != 2 or depth_mm.dtype != np.uint16:
        raise ValueError("depth_mm must be uint16 (H, W)")
    h, w = depth_mm.shape
    if (intrinsics.width, intrinsics.height) != (w, h):
        raise ValueError("depth_mm and intrinsics size mismatch")

    bg_mask = depth_mm > 0
    if valid_mask is not None:
        bg_mask &= np.asarray(valid_mask, dtype=bool)
    pad = int(params.box_dilate_px)
    for box in excluded_boxes:
        x1, y1, x2, y2 = (int(v) for v in box)
        bx1, by1 = max(0, x1 - pad), max(0, y1 - pad)
        bx2, by2 = min(w, x2 + pad), min(h, y2 + pad)
        if bx2 > bx1 and by2 > by1:
            bg_mask[by1:by2, bx1:bx2] = False

    stride = int(params.ground_stride)

    def _fit_mask(mask_2d: np.ndarray, expected_z: float | None = None) -> GroundPlane | None:
        sampled = np.zeros_like(depth_mm, dtype=np.uint16)
        sampled[::stride, ::stride] = np.where(mask_2d[::stride, ::stride], depth_mm[::stride, ::stride], 0)
        points, _ = backproject(sampled, intrinsics)
        if len(points) < params.ground_min_points:
            return None
        down = voxel_downsample(points, params.ground_leaf_mm)
        if len(down) < MIN_PLANE_POINTS:
            return None
        try:
            rng = np.random.default_rng(params.seed)
            normal, d_mm, _ = fit_plane_ransac(down, params.ground_thresh_mm, params.ground_iters, rng)
            centroid = down.mean(axis=0)
            if float(normal @ (-centroid)) < 0:
                normal = -normal
                d_mm = -d_mm
            if abs(float(normal[2])) < params.ground_min_nz:
                return None
            if expected_z is not None:
                center_z = -float(d_mm) / float(normal[2])
                if abs(center_z - expected_z) > params.ground_band_mm:
                    return None
            inlier_ratio = float(np.mean(np.abs(points @ normal + d_mm) < params.ground_thresh_mm))
            if inlier_ratio >= params.ground_min_inlier_ratio:
                return GroundPlane(normal.astype(np.float64), float(d_mm), inlier_ratio, "ransac")
        except (ValueError, np.linalg.LinAlgError):
            return None
        return None

    band = float(params.ground_band_mm)
    if params.nominal_ground_z_mm > 0:
        nom_z = float(params.nominal_ground_z_mm)
        band_mask = bg_mask & (depth_mm >= max(1.0, nom_z - band)) & (depth_mm <= nom_z + band)
        fitted = _fit_mask(band_mask, expected_z=nom_z)
        if fitted is not None:
            return fitted
        nominal_n = _nominal_ground_unit(params)
        nominal_d = float(-nominal_n[2] * nom_z)
        return GroundPlane(nominal_n, nominal_d, 1.0, "nominal")

    bg_sampled_depths = depth_mm[::stride, ::stride][bg_mask[::stride, ::stride]]
    if len(bg_sampled_depths) >= params.ground_min_points:
        z85 = float(np.percentile(bg_sampled_depths, 85.0))
        far_mask = bg_mask & (depth_mm >= max(1.0, z85 - band))
        fitted = _fit_mask(far_mask)
        if fitted is not None:
            return fitted

    return _fit_mask(bg_mask)


def _keep_largest_component(mask_u8: np.ndarray) -> np.ndarray:
    """保留二值掩码中的最大连通域，剔除孤立噪点碎片。"""
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if n_labels <= 1:
        return mask_u8
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = 1 + int(np.argmax(areas))
    return np.where(labels == best, np.uint8(255), np.uint8(0))


def _plane_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """在平面内构造对齐相机光学 +X 轴的右手正交单位基 (e1, e2)。

    水平正对相机（normal=[0,0,-1]）时，e1=[1,0,0] 向右、e2=[0,1,0] 向下，
    避免法向微抖导致 argmin 切换引起偏航角发生 90° 跳变。
    """
    unit = np.asarray(normal, dtype=np.float64)
    unit = unit / np.linalg.norm(unit)
    x_cam = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    e1 = x_cam - float(x_cam @ unit) * unit
    n1 = float(np.linalg.norm(e1))
    if n1 < 1e-6:
        y_cam = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        e1 = y_cam - float(y_cam @ unit) * unit
        n1 = float(np.linalg.norm(e1))
    e1 = e1 / n1
    e2 = np.cross(-unit, e1)
    e2 = e2 / float(np.linalg.norm(e2))
    return e1, e2


def fold_square_yaw(angle_rad: float) -> float:
    """将正方形偏航角按 90° 对称折叠到 [-pi/4, pi/4) 弧度区间。"""
    half_pi = 0.5 * math.pi
    folded = (float(angle_rad) + 0.25 * math.pi) % half_pi - 0.25 * math.pi
    if folded >= 0.25 * math.pi - 1e-12:
        folded -= half_pi
    return float(folded)


def wrap_angle_pi(angle_rad: float) -> float:
    """将角度规整到 [-pi, pi) 弧度区间。"""
    two_pi = 2.0 * math.pi
    wrapped = (float(angle_rad) + math.pi) % two_pi - math.pi
    if wrapped >= math.pi - 1e-12:
        wrapped -= two_pi
    return float(wrapped)


def resolve_directed_yaw(geom_yaw_rad: float, color_angle_deg: float | None) -> float:
    """结合几何 90° 边线角与红蓝指向角（蓝->红），恢复 [-pi, pi) 有向偏航角。"""
    base = fold_square_yaw(geom_yaw_rad)
    if color_angle_deg is None or not math.isfinite(float(color_angle_deg)):
        return base
    target = math.radians(float(color_angle_deg))
    half_pi = 0.5 * math.pi
    candidates = [wrap_angle_pi(base + k * half_pi) for k in (-2, -1, 0, 1, 2)]
    return min(candidates, key=lambda cand: abs(wrap_angle_pi(cand - target)))


def _raycast_mask_to_plane(
    xs: np.ndarray,
    ys: np.ndarray,
    p0: np.ndarray,
    normal: np.ndarray,
    d_final: float,
    e1: np.ndarray,
    e2: np.ndarray,
    intrinsics: Intrinsics,
) -> tuple[np.ndarray, np.ndarray]:
    """将像素坐标沿相机射线反投影到拟合顶面，返回有效掩码及平面二维坐标。"""
    ray_x = (xs.astype(np.float64) - intrinsics.cx) / intrinsics.fx
    ray_y = (ys.astype(np.float64) - intrinsics.cy) / intrinsics.fy
    denom = ray_x * float(normal[0]) + ray_y * float(normal[1]) + float(normal[2])
    valid = denom < -1e-6
    if not np.any(valid):
        return valid, np.empty((0, 2), dtype=np.float64)
    t = -float(d_final) / denom[valid]
    pts_3d = np.column_stack((t * ray_x[valid], t * ray_y[valid], t))
    rel = pts_3d - p0
    return valid, np.column_stack((rel @ e1, rel @ e2))


def _extract_outer_contour_2d(
    local_mask: np.ndarray,
    box_origin: tuple[int, int],
    p0: np.ndarray,
    normal: np.ndarray,
    d_final: float,
    e1: np.ndarray,
    e2: np.ndarray,
    intrinsics: Intrinsics,
) -> np.ndarray:
    """仅提取顶面掩码外轮廓像素（忽略内部反光孔洞）并反投影到平面二维坐标。"""
    contours, _ = cv2.findContours(local_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.empty((0, 2), dtype=np.float64)
    main_cnt = max(contours, key=cv2.contourArea)
    pts_px = main_cnt.reshape(-1, 2).astype(np.float64)
    _, xy_2d = _raycast_mask_to_plane(
        pts_px[:, 0] + float(box_origin[0]),
        pts_px[:, 1] + float(box_origin[1]),
        p0, normal, d_final, e1, e2, intrinsics,
    )
    return xy_2d


def _edge_occlusion_ratios(
    u_lo: float,
    u_hi: float,
    v_lo: float,
    v_hi: float,
    yaw_rad: float,
    p0: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    depth_mm: np.ndarray,
    intrinsics: Intrinsics,
    step_mm: float,
) -> tuple[float, float, float, float]:
    """检测四条候选边外侧是真实落差还是阴影空洞/近距遮挡，返回 [u_lo, u_hi, v_lo, v_hi] 遮挡占比。"""
    h, w = depth_mm.shape
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    out_mm = max(8.0, 2.5 * float(step_mm))
    n_samples = 9
    fracs = np.linspace(0.15, 0.85, n_samples)

    def _side_ratio(u_coords: np.ndarray, v_coords: np.ndarray) -> float:
        x_e1 = u_coords * c - v_coords * s
        x_e2 = u_coords * s + v_coords * c
        pts = p0[None, :] + x_e1[:, None] * e1[None, :] + x_e2[:, None] * e2[None, :]
        valid_z = pts[:, 2] > 1.0
        if not np.any(valid_z):
            return 0.0
        pts = pts[valid_z]
        px = np.round(intrinsics.fx * pts[:, 0] / pts[:, 2] + intrinsics.cx).astype(np.int64)
        py = np.round(intrinsics.fy * pts[:, 1] / pts[:, 2] + intrinsics.cy).astype(np.int64)
        in_img = (px >= 0) & (px < w) & (py >= 0) & (py < h)
        if not np.any(in_img):
            return 1.0
        z_obs = depth_mm[py[in_img], px[in_img]].astype(np.float64)
        z_exp = pts[in_img, 2]
        occluded = (z_obs == 0.0) | (z_obs < z_exp - 20.0)
        return float(np.mean(occluded))

    v_pts = v_lo + fracs * (v_hi - v_lo)
    u_pts = u_lo + fracs * (u_hi - u_lo)
    return (
        _side_ratio(np.full(n_samples, u_lo - out_mm), v_pts),
        _side_ratio(np.full(n_samples, u_hi + out_mm), v_pts),
        _side_ratio(u_pts, np.full(n_samples, v_lo - out_mm)),
        _side_ratio(u_pts, np.full(n_samples, v_hi + out_mm)),
    )


def fit_fixed_square_2d(
    edge_xy: np.ndarray,
    nominal_size_mm: float,
    step_mm: float = 2.0,
    erode_mm: float = 0.0,
    edge_occlusion: tuple[float, float, float, float] | None = None,
    occlusion_probe=None,
) -> dict:
    """在平面二维坐标下对外轮廓点做固定边长正方形 L-Shape 拟合，输出中心、偏航角与残差。"""
    pts = np.asarray(edge_xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 4:
        raise ValueError("edge_xy must have shape (N, 2) with N >= 4")

    l_eff = max(10.0, float(nominal_size_mm) - 2.0 * max(0.0, float(erode_mm)))
    delta = max(6.0, 2.5 * float(step_mm))

    def _eval_angles(thetas: np.ndarray) -> np.ndarray:
        c = np.cos(thetas)
        s = np.sin(thetas)
        u = pts[:, 0][None, :] * c[:, None] + pts[:, 1][None, :] * s[:, None]
        v = -pts[:, 0][None, :] * s[:, None] + pts[:, 1][None, :] * c[:, None]
        u_lo = np.percentile(u, 4.0, axis=1)
        u_hi = np.percentile(u, 96.0, axis=1)
        v_lo = np.percentile(v, 4.0, axis=1)
        v_hi = np.percentile(v, 96.0, axis=1)
        du = np.minimum(np.abs(u - u_lo[:, None]), np.abs(u - u_hi[:, None]))
        dv = np.minimum(np.abs(v - v_lo[:, None]), np.abs(v - v_hi[:, None]))
        huber = np.mean(np.minimum(np.minimum(du, dv), delta), axis=1)
        size_pen = 0.04 * (np.abs((u_hi - u_lo) - l_eff) + np.abs((v_hi - v_lo) - l_eff))
        return huber + size_pen

    coarse = np.linspace(-0.25 * math.pi, 0.25 * math.pi, 45, endpoint=False)
    best_coarse = float(coarse[int(np.argmin(_eval_angles(coarse)))])

    fine = np.linspace(best_coarse - math.radians(2.5), best_coarse + math.radians(2.5), 21)
    yaw_rad = fold_square_yaw(float(fine[int(np.argmin(_eval_angles(fine)))]))

    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    u = pts[:, 0] * c + pts[:, 1] * s
    v = -pts[:, 0] * s + pts[:, 1] * c
    u_lo0, u_hi0 = np.percentile(u, [4.0, 96.0])
    v_lo0, v_hi0 = np.percentile(v, [4.0, 96.0])
    band = max(6.0, 2.2 * float(step_mm))

    def _refine_edge(coord: np.ndarray, perp: np.ndarray, target: float) -> tuple[float, float, int]:
        mask = np.abs(coord - target) <= band
        cnt = int(np.count_nonzero(mask))
        if cnt < 3:
            return float(target), 0.0, cnt
        val = float(np.median(coord[mask]))
        p_vals = perp[mask]
        cov = min(1.0, float(np.max(p_vals) - np.min(p_vals)) / l_eff)
        return val, cov, cnt

    u_lo, cov_ulo, cnt_ulo = _refine_edge(u, v, float(u_lo0))
    u_hi, cov_uhi, cnt_uhi = _refine_edge(u, v, float(u_hi0))
    v_lo, cov_vlo, cnt_vlo = _refine_edge(v, u, float(v_lo0))
    v_hi, cov_vhi, cnt_vhi = _refine_edge(v, u, float(v_hi0))

    if edge_occlusion is None and occlusion_probe is not None:
        edge_occlusion = occlusion_probe(u_lo, u_hi, v_lo, v_hi, yaw_rad)
    occ_ulo, occ_uhi, occ_vlo, occ_vhi = (
        edge_occlusion if edge_occlusion is not None else (0.0, 0.0, 0.0, 0.0)
    )

    def _resolve_axis_center(
        lo: float, hi: float,
        cov_lo: float, cov_hi: float,
        cnt_lo: int, cnt_hi: int,
        occ_lo: float, occ_hi: float,
    ) -> float:
        span = hi - lo
        if span < l_eff - 8.0:
            if occ_hi > occ_lo + 0.25:
                return lo + 0.5 * l_eff
            if occ_lo > occ_hi + 0.25:
                return hi - 0.5 * l_eff
            if cov_lo > cov_hi + 0.12 or cnt_lo > cnt_hi * 1.25:
                return lo + 0.5 * l_eff
            if cov_hi > cov_lo + 0.12 or cnt_hi > cnt_lo * 1.25:
                return hi - 0.5 * l_eff
        elif span > l_eff + 8.0:
            if cov_lo > cov_hi + 0.15 and cnt_lo > cnt_hi * 1.25:
                return lo + 0.5 * l_eff
            if cov_hi > cov_lo + 0.15 and cnt_hi > cnt_lo * 1.25:
                return hi - 0.5 * l_eff
        return 0.5 * (lo + hi)

    cu = _resolve_axis_center(u_lo, u_hi, cov_ulo, cov_uhi, cnt_ulo, cnt_uhi, occ_ulo, occ_uhi)
    cv = _resolve_axis_center(v_lo, v_hi, cov_vlo, cov_vhi, cnt_vlo, cnt_vhi, occ_vlo, occ_vhi)

    half_l = 0.5 * l_eff
    du_sq = np.minimum(np.abs(u - (cu - half_l)), np.abs(u - (cu + half_l)))
    dv_sq = np.minimum(np.abs(v - (cv - half_l)), np.abs(v - (cv + half_l)))
    d_sorted = np.sort(np.minimum(du_sq, dv_sq))
    n_keep = max(4, int(math.ceil(0.75 * len(d_sorted))))
    edge_rms_mm = float(np.sqrt(np.mean(d_sorted[:n_keep] ** 2)))

    return {
        "center_2d": (float(cu * c - cv * s), float(cu * s + cv * c)),
        "center_uv": (float(cu), float(cv)),
        "yaw_rad": float(yaw_rad),
        "edge_rms_mm": float(edge_rms_mm),
        "nominal_size_mm": float(nominal_size_mm),
        "effective_size_mm": float(l_eff),
        "observed_span_mm": (float(u_hi - u_lo), float(v_hi - v_lo)),
    }


def _border_dead_splits(
    depth_mm: np.ndarray, valid_mask: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """区分物理图像边界/校正无效区与贴边直连零深度盲区，避免远景黑洞顺物体阴影反噬中心。"""
    h, w = depth_mm.shape
    frame_dead = np.zeros((h, w), dtype=bool)
    if valid_mask is not None:
        frame_dead |= ~np.asarray(valid_mask, dtype=bool)
    frame_dead[0, :] = True
    frame_dead[h - 1, :] = True
    frame_dead[:, 0] = True
    frame_dead[:, w - 1] = True

    zero = depth_mm == 0
    band_x = max(1, min(w // 4, max(16, int(round(0.16 * w)))))
    band_y = max(1, min(h // 4, max(16, int(round(0.16 * h)))))
    band_dead = np.zeros((h, w), dtype=bool)
    # 只沿四边垂直向内推进到首个有效深度，阻断斜向阴影桥与远景空洞跨图传染。
    band_dead[:, :band_x] |= np.cumprod(zero[:, :band_x], axis=1).astype(bool)
    band_dead[:, w - band_x:] |= np.cumprod(zero[:, w - band_x:][:, ::-1], axis=1)[:, ::-1].astype(bool)
    band_dead[:band_y, :] |= np.cumprod(zero[:band_y, :], axis=0).astype(bool)
    band_dead[h - band_y:, :] |= np.cumprod(zero[h - band_y:, :][::-1, :], axis=0)[::-1, :].astype(bool)
    return frame_dead, band_dead


def _border_dead_mask(depth_mm: np.ndarray, valid_mask: np.ndarray | None) -> np.ndarray:
    """标记图像边界、校正无效区以及贴边直连零深度盲区（如双目左缘盲区）。"""
    frame_dead, band_dead = _border_dead_splits(depth_mm, valid_mask)
    return frame_dead | band_dead


def _project_disc_to_plane(
    center_mm: np.ndarray,
    normal: np.ndarray,
    d_plane: float,
    intrinsics: Intrinsics,
    radius_mm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """将顶面接触圆盘投影到像素格网，返回圆盘内像素 (iu, iv)、期望深度及总网格点数。"""
    cz = float(center_mm[2])
    if cz <= 1.0 or radius_mm <= 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, np.empty(0, dtype=np.float64), 0
    cu = intrinsics.fx * float(center_mm[0]) / cz + intrinsics.cx
    cv = intrinsics.fy * float(center_mm[1]) / cz + intrinsics.cy
    rx = max(1, int(math.ceil(radius_mm * intrinsics.fx / cz)) + 2)
    ry = max(1, int(math.ceil(radius_mm * intrinsics.fy / cz)) + 2)
    u_vals = np.arange(int(math.floor(cu)) - rx, int(math.ceil(cu)) + rx + 1, dtype=np.float64)
    v_vals = np.arange(int(math.floor(cv)) - ry, int(math.ceil(cv)) + ry + 1, dtype=np.float64)
    uu, vv = np.meshgrid(u_vals, v_vals)
    ray_x = (uu - intrinsics.cx) / intrinsics.fx
    ray_y = (vv - intrinsics.cy) / intrinsics.fy
    denom = ray_x * float(normal[0]) + ray_y * float(normal[1]) + float(normal[2])
    valid_ray = denom < -1e-6
    t = np.zeros_like(denom)
    t[valid_ray] = -float(d_plane) / denom[valid_ray]
    valid_ray &= (t > 0)
    dx = t * ray_x - float(center_mm[0])
    dy = t * ray_y - float(center_mm[1])
    dz = t - float(center_mm[2])
    in_disc = valid_ray & ((dx * dx + dy * dy + dz * dz) <= radius_mm * radius_mm)
    total_disc = int(np.count_nonzero(in_disc))
    return uu[in_disc].astype(np.int64), vv[in_disc].astype(np.int64), t[in_disc], total_disc


def _center_support_ratio(
    center_mm: np.ndarray,
    normal: np.ndarray,
    d_final: float,
    intrinsics: Intrinsics,
    inlier_mask_img: np.ndarray,
    radius_mm: float,
) -> float:
    """检查几何中心周围接触圆盘内的平面内点覆盖率，避免中心落在大空洞或接缝。"""
    h, w = inlier_mask_img.shape
    iu, iv, _, total_disc = _project_disc_to_plane(center_mm, normal, d_final, intrinsics, radius_mm)
    if total_disc == 0:
        return 0.0
    inside = (iu >= 0) & (iu < w) & (iv >= 0) & (iv < h)
    if not np.any(inside):
        return 0.0
    supported = int(np.count_nonzero(inlier_mask_img[iv[inside], iu[inside]] > 0))
    return float(supported / total_disc)


def build_inner_square_mask(
    top_mask: np.ndarray,
    intrinsics: Intrinsics,
    center_mm: Sequence[float],
    normal: Sequence[float],
    plane_axes: Sequence[Sequence[float]],
    yaw_rad: float,
    nominal_size_mm: float,
    inner_scale: float = 0.70,
) -> np.ndarray:
    """基于固定边长拟合结果对顶面掩码按物理尺寸内缩，远离边缘反光与色溢供判色使用。"""
    h, w = top_mask.shape[:2]
    ys, xs = np.nonzero(top_mask > 0)
    if len(xs) == 0:
        return np.zeros((h, w), dtype=np.uint8)
    c_mm = np.asarray(center_mm, dtype=np.float64)
    n_vec = np.asarray(normal, dtype=np.float64)
    e1 = np.asarray(plane_axes[0], dtype=np.float64)
    e2 = np.asarray(plane_axes[1], dtype=np.float64)
    d_plane = float(-n_vec @ c_mm)

    valid, xy_2d = _raycast_mask_to_plane(xs, ys, c_mm, n_vec, d_plane, e1, e2, intrinsics)
    if not np.any(valid):
        return top_mask.copy()
    c, s = math.cos(float(yaw_rad)), math.sin(float(yaw_rad))
    u = xy_2d[:, 0] * c + xy_2d[:, 1] * s
    v = -xy_2d[:, 0] * s + xy_2d[:, 1] * c
    half = 0.5 * float(nominal_size_mm) * float(inner_scale)
    keep = (np.abs(u) <= half) & (np.abs(v) <= half)
    if not np.any(keep):
        return top_mask.copy()
    inner = np.zeros((h, w), dtype=np.uint8)
    inner[ys[valid][keep], xs[valid][keep]] = 255
    return inner


def _project_points_px(pts_3d: np.ndarray, intrinsics: Intrinsics) -> list[list[float]] | None:
    """将相机坐标系下 3D 点集透视投影到像素列表，任一点深度无效时返回 None。"""
    pts = np.asarray(pts_3d, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or np.any(pts[:, 2] <= 1.0):
        return None
    px = intrinsics.fx * pts[:, 0] / pts[:, 2] + intrinsics.cx
    py = intrinsics.fy * pts[:, 1] / pts[:, 2] + intrinsics.cy
    return [[round(float(u), 1), round(float(v), 1)] for u, v in zip(px, py)]


def project_plane_square_px(
    center_mm: Sequence[float],
    plane_axes: Sequence[Sequence[float]],
    yaw_rad: float,
    size_mm: float,
    intrinsics: Intrinsics,
) -> list[list[float]] | None:
    """将 3D 顶面拟合正方形（或内缩判色框）四角反投影到像素坐标。"""
    if float(size_mm) <= 0:
        return None
    c_mm = np.asarray(center_mm, dtype=np.float64)
    e1 = np.asarray(plane_axes[0], dtype=np.float64)
    e2 = np.asarray(plane_axes[1], dtype=np.float64)
    half = 0.5 * float(size_mm)
    c, s = math.cos(float(yaw_rad)), math.sin(float(yaw_rad))
    uv_corners = ((-half, -half), (half, -half), (half, half), (-half, half))
    pts_3d = np.array([
        c_mm + (u * c - v * s) * e1 + (u * s + v * c) * e2
        for u, v in uv_corners
    ], dtype=np.float64)
    return _project_points_px(pts_3d, intrinsics)


def _project_rect2d_px(
    p0: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    rect_2d,
    intrinsics: Intrinsics,
) -> list[list[float]] | None:
    """将平面内 minAreaRect 四角反投影到像素坐标。"""
    box_2d = cv2.boxPoints(rect_2d)
    pts_3d = np.array([p0 + float(x) * e1 + float(y) * e2 for x, y in box_2d], dtype=np.float64)
    return _project_points_px(pts_3d, intrinsics)


def _make_full_mask(
    local_mask: np.ndarray,
    box_roi: tuple[int, int, int, int],
    img_shape: tuple[int, int],
) -> np.ndarray:
    """将局部 ROI 二值掩码映射回整幅图像坐标系用于可视化诊断。"""
    x1, y1, x2, y2 = box_roi
    full = np.zeros(img_shape, dtype=np.uint8)
    full[y1:y2, x1:x2] = local_mask
    return full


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
    depth_mm: np.ndarray | None = None,
    frame_touch_roi: np.ndarray | None = None,
) -> tuple[dict, np.ndarray | None]:
    """对单张剥离平面执行腐蚀净化、SVD 精化、固定正方形 L-Shape 拟合与门控。"""
    x1, y1, x2, y2 = box_roi
    h, w = img_shape
    local_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    local_mask[uv_raw[:, 1] - y1, uv_raw[:, 0] - x1] = 255
    local_mask = _keep_largest_component(local_mask)
    raw_local = local_mask.copy()

    if params.erode_px > 0:
        ksize = 2 * int(params.erode_px) + 1
        kernel = np.ones((ksize, ksize), dtype=np.uint8)
        eroded = _keep_largest_component(cv2.erode(local_mask, kernel, iterations=1))
        if np.count_nonzero(eroded) < params.min_top_points:
            return {
                "status": "rejected",
                "reason": "insufficient_eroded_points",
                "diag_mask": _make_full_mask(raw_local, box_roi, img_shape),
            }, None
        local_mask = eroded

    keep_px = local_mask[uv_raw[:, 1] - y1, uv_raw[:, 0] - x1] > 0
    pts_in = pts_raw[keep_px].astype(np.float64)
    uv_in = uv_raw[keep_px]
    if len(pts_in) < params.min_top_points:
        return {
            "status": "rejected",
            "reason": "too_few_plane_inliers",
            "diag_mask": _make_full_mask(local_mask, box_roi, img_shape),
        }, None

    p0 = pts_in.mean(axis=0)
    _, singular, vt = np.linalg.svd(pts_in - p0, full_matrices=False)
    if len(singular) < 2 or singular[1] <= 1e-6:
        return {
            "status": "rejected",
            "reason": "degenerate_plane",
            "diag_mask": _make_full_mask(local_mask, box_roi, img_shape),
        }, None
    normal = vt[-1]
    if float(normal @ (-p0)) < 0:
        normal = -normal
    d_final = float(-normal @ p0)

    e1, e2 = _plane_basis(normal)
    centered = pts_in - p0
    xy_2d = np.column_stack((centered @ e1, centered @ e2)).astype(np.float32)
    rect_2d = cv2.minAreaRect(xy_2d)
    (cx2d, cy2d), (rw, rh), angle_deg = rect_2d
    geom_center_mm = p0 + float(cx2d) * e1 + float(cy2d) * e2
    long_mm, short_mm = float(max(rw, rh)), float(min(rw, rh))
    obs_rect_px = _project_rect2d_px(p0, e1, e2, rect_2d, intrinsics)
    diag_mask = _make_full_mask(local_mask, box_roi, img_shape)

    cos_tilt = min(1.0, abs(float(normal @ ref_up)))
    tilt_deg = math.degrees(math.acos(cos_tilt))
    if tilt_deg > params.max_top_tilt_deg:
        return {
            "status": "rejected",
            "reason": f"excessive_top_tilt_{tilt_deg:.1f}deg",
            "extent_mm": [long_mm, short_mm],
            "tilt_deg": float(tilt_deg),
            "inlier_count": int(len(pts_in)),
            "obs_rect_px": obs_rect_px,
            "diag_mask": diag_mask,
        }, None

    pixel_areas = (
        (pts_in[:, 2] / intrinsics.fx)
        * (pts_in[:, 2] / intrinsics.fy)
        / max(0.2, abs(float(normal[2])))
    )
    step_mm = float(np.median(pts_in[:, 2])) / math.sqrt(intrinsics.fx * intrinsics.fy)
    rect_area = max(1e-6, (long_mm + step_mm) * (short_mm + step_mm))
    fill_ratio = min(1.0, float(np.sum(pixel_areas)) / rect_area)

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
            "fill_ratio": float(fill_ratio),
            "tilt_deg": float(tilt_deg),
            "inlier_count": int(len(pts_in)),
            "obs_rect_px": obs_rect_px,
            "diag_mask": diag_mask,
        }, None

    if fill_ratio < params.min_top_fill_ratio:
        return {
            "status": "rejected",
            "reason": "low_fill_ratio",
            "extent_mm": [long_mm, short_mm],
            "fill_ratio": float(fill_ratio),
            "tilt_deg": float(tilt_deg),
            "inlier_count": int(len(pts_in)),
            "obs_rect_px": obs_rect_px,
            "diag_mask": diag_mask,
        }, None

    erode_mm = float(params.erode_px) * step_mm
    est_side_mm = 0.5 * (long_mm + short_mm) + 2.0 * erode_mm
    nominal_size_mm = (
        float(params.block_nominal_mm)
        if est_side_mm > params.size_split_mm
        else float(params.top_nominal_mm)
    )

    touch_px = int(np.count_nonzero((raw_local > 0) & (dead_touch_roi > 0)))
    frame_touch_px = (
        int(np.count_nonzero((raw_local > 0) & (frame_touch_roi > 0)))
        if frame_touch_roi is not None
        else touch_px
    )
    # 仅贴近盲区/远景零深度带但本身双边尺寸与填充率均完整时，不误判为边界截断。
    is_full_intact = (
        (short_mm + 2.0 * erode_mm) >= 0.90 * nominal_size_mm
        and fill_ratio >= 0.78
    )
    if frame_touch_px >= 6 or (touch_px >= 6 and not is_full_intact):
        return {
            "status": "rejected",
            "reason": "clipped_by_border",
            "extent_mm": [long_mm, short_mm],
            "fill_ratio": float(fill_ratio),
            "tilt_deg": float(tilt_deg),
            "border_touch_px": touch_px,
            "inlier_count": int(len(pts_in)),
            "obs_rect_px": obs_rect_px,
            "diag_mask": diag_mask,
        }, None
    yaw_rad = fold_square_yaw(math.radians(float(angle_deg)))
    edge_rms_mm = 0.0
    if params.use_fixed_square_fit:
        edge_xy = _extract_outer_contour_2d(
            local_mask, (x1, y1), p0, normal, d_final, e1, e2, intrinsics
        )
        if len(edge_xy) < 12:
            edge_xy = xy_2d.astype(np.float64)
        probe = None
        if depth_mm is not None:
            def probe(u_lo, u_hi, v_lo, v_hi, yaw_val):
                return _edge_occlusion_ratios(
                    u_lo, u_hi, v_lo, v_hi, yaw_val, p0, e1, e2, depth_mm, intrinsics, step_mm
                )
        sq_fit = fit_fixed_square_2d(
            edge_xy,
            nominal_size_mm=nominal_size_mm,
            step_mm=step_mm,
            erode_mm=erode_mm,
            occlusion_probe=probe,
        )
        edge_rms_mm = float(sq_fit["edge_rms_mm"])
        yaw_rad = float(sq_fit["yaw_rad"])
        geom_center_mm = p0 + sq_fit["center_2d"][0] * e1 + sq_fit["center_2d"][1] * e2

    fit_square_px = project_plane_square_px(
        geom_center_mm, (e1, e2), yaw_rad, nominal_size_mm, intrinsics
    )
    out_mask = np.zeros((h, w), dtype=np.uint8)
    out_mask[uv_in[:, 1], uv_in[:, 0]] = 255
    support_ratio = _center_support_ratio(
        geom_center_mm, normal, d_final, intrinsics, out_mask, params.center_support_radius_mm
    )
    if support_ratio < params.min_center_support_ratio:
        return {
            "status": "rejected",
            "reason": "insufficient_center_support",
            "center_mm": geom_center_mm.tolist(),
            "extent_mm": [long_mm, short_mm],
            "fill_ratio": float(fill_ratio),
            "center_support_ratio": float(support_ratio),
            "edge_rms_mm": float(edge_rms_mm),
            "nominal_size_mm": float(nominal_size_mm),
            "tilt_deg": float(tilt_deg),
            "inlier_count": int(len(pts_in)),
            "obs_rect_px": obs_rect_px,
            "fit_square_px": fit_square_px,
            "diag_mask": out_mask,
        }, None

    if params.use_fixed_square_fit and edge_rms_mm > params.fixed_fit_max_residual_mm:
        return {
            "status": "rejected",
            "reason": "high_square_fit_residual",
            "center_mm": geom_center_mm.tolist(),
            "extent_mm": [long_mm, short_mm],
            "fill_ratio": float(fill_ratio),
            "center_support_ratio": float(support_ratio),
            "edge_rms_mm": float(edge_rms_mm),
            "nominal_size_mm": float(nominal_size_mm),
            "tilt_deg": float(tilt_deg),
            "inlier_count": int(len(pts_in)),
            "obs_rect_px": obs_rect_px,
            "fit_square_px": fit_square_px,
            "diag_mask": out_mask,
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
        "plane_axes": [e1.tolist(), e2.tolist()],
        "yaw_rad": float(yaw_rad),
        "nominal_size_mm": float(nominal_size_mm),
        "edge_rms_mm": float(edge_rms_mm),
        "height_above_ground_mm": height_above_ground,
        "extent_mm": [long_mm, short_mm],
        "rect_angle_deg": float(angle_deg),
        "tilt_deg": float(tilt_deg),
        "fill_ratio": float(fill_ratio),
        "center_support_ratio": float(support_ratio),
        "inlier_count": int(len(pts_in)),
        "residual_rms_mm": float(np.sqrt(np.mean(residual ** 2))),
        "obs_rect_px": obs_rect_px,
        "fit_square_px": fit_square_px,
        "_elev_mm": float(elev_mm),
    }, out_mask


def _backproject_roi(
    depth_mm: np.ndarray,
    intrinsics: Intrinsics,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    roi_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """仅对 [y1:y2, x1:x2] 局部 ROI 有效深度像素做反投影，避免整图拷贝与扫描。"""
    sub_depth = depth_mm[y1:y2, x1:x2]
    valid = sub_depth > 0
    if roi_mask is not None:
        valid &= roi_mask
    lv, lu = np.nonzero(valid)
    if len(lv) == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 2), dtype=np.int64)
    u = lu + x1
    v = lv + y1
    z = sub_depth[lv, lu].astype(np.float32)
    x = (u.astype(np.float32) - intrinsics.cx) * z / intrinsics.fx
    y = (v.astype(np.float32) - intrinsics.cy) * z / intrinsics.fy
    return np.stack([x, y, z], axis=1), np.stack([u, v], axis=1)


def _grow_coplanar_region(
    depth_mm: np.ndarray,
    intrinsics: Intrinsics,
    valid_mask: np.ndarray | None,
    ground_plane: GroundPlane | None,
    box: tuple[int, int, int, int],
    n_plane: np.ndarray,
    d_plane: float,
    seed_uv: np.ndarray,
    params: OverheadParams,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]] | None:
    """在检测框外扩区生长共面连通点云，修复 YOLO 框截断物块边缘导致中心与角度偏移。"""
    h, w = depth_mm.shape
    pad = int(params.region_grow_pad_px)
    if pad <= 0 or len(seed_uv) == 0:
        return None
    x1, y1, x2, y2 = box
    gx1, gy1 = max(0, x1 - pad), max(0, y1 - pad)
    gx2, gy2 = min(w, x2 + pad), min(h, y2 + pad)

    roi_mask = None if valid_mask is None else np.asarray(valid_mask[gy1:gy2, gx1:gx2], dtype=bool)
    pts_pad, uv_pad = _backproject_roi(depth_mm, intrinsics, gx1, gy1, gx2, gy2, roi_mask=roi_mask)
    if len(pts_pad) < params.min_top_points:
        return None

    in_plane = np.abs(pts_pad @ n_plane + d_plane) < params.plane_thresh_mm
    if ground_plane is not None:
        in_plane &= (pts_pad @ ground_plane.normal + ground_plane.d_mm) >= params.min_object_height_mm
    elif params.max_object_z_mm > 0:
        in_plane &= pts_pad[:, 2] <= params.max_object_z_mm

    pts_cand = pts_pad[in_plane]
    uv_cand = uv_pad[in_plane]
    if len(pts_cand) <= len(seed_uv):
        return None

    fg = np.zeros((gy2 - gy1, gx2 - gx1), dtype=np.uint8)
    fg[uv_cand[:, 1] - gy1, uv_cand[:, 0] - gx1] = 255
    n_cc, cc_labels = cv2.connectedComponents(fg, connectivity=8)
    if n_cc <= 1:
        return None
    seed_lbls = cc_labels[seed_uv[:, 1] - gy1, seed_uv[:, 0] - gx1]
    keep_lbls = {int(v) for v in np.unique(seed_lbls) if int(v) > 0}
    if not keep_lbls:
        return None
    pt_lbls = cc_labels[uv_cand[:, 1] - gy1, uv_cand[:, 0] - gx1]
    keep = np.isin(pt_lbls, list(keep_lbls))
    if np.count_nonzero(keep) <= len(seed_uv):
        return None
    return pts_cand[keep], uv_cand[keep], (gx1, gy1, gx2, gy2)


def _split_merged_depth_component(
    comp_mask: np.ndarray,
    side_px: float,
    min_area: int,
) -> list[np.ndarray]:
    """拆分同高粘连连通域（如并排紧贴的同高物块）。"""
    area = int(np.count_nonzero(comp_mask))
    expected_area = max(1.0, float(side_px) * float(side_px))
    if area <= 1.35 * expected_area or side_px < 12.0:
        return [comp_mask]

    dist = cv2.distanceTransform(comp_mask, cv2.DIST_L2, 5)
    r = max(3, int(round(0.32 * side_px)))
    dilated = cv2.dilate(dist, np.ones((2 * r + 1, 2 * r + 1), dtype=np.uint8))
    peak_mask = ((dist >= 0.25 * side_px) & (dist >= dilated - 1e-4)).astype(np.uint8) * 255
    n_pk, pk_labels, _, pk_centroids = cv2.connectedComponentsWithStats(peak_mask, connectivity=8)
    raw_peaks = [
        (float(dist[pk_labels == lbl].max()), float(pk_centroids[lbl][0]), float(pk_centroids[lbl][1]))
        for lbl in range(1, n_pk)
    ]
    raw_peaks.sort(key=lambda item: -item[0])

    peaks: list[tuple[float, float]] = []
    min_sep = 0.65 * side_px
    for _, px, py in raw_peaks:
        if all(math.hypot(px - ox, py - oy) >= min_sep for ox, oy in peaks):
            peaks.append((px, py))

    ys, xs = np.nonzero(comp_mask > 0)
    if len(peaks) >= 2:
        peaks_arr = np.asarray(peaks, dtype=np.float64)
        d2 = (xs[:, None] - peaks_arr[None, :, 0]) ** 2 + (ys[:, None] - peaks_arr[None, :, 1]) ** 2
        assign = np.argmin(d2, axis=1)
        subs = []
        for pi in range(len(peaks)):
            sel = assign == pi
            if int(np.count_nonzero(sel)) >= min_area:
                sub = np.zeros_like(comp_mask)
                sub[ys[sel], xs[sel]] = 255
                subs.append(sub)
        if len(subs) >= 2:
            return subs

    if len(xs) >= min_area:
        pts_xy = np.column_stack((xs, ys)).astype(np.float32)
        (cx, cy), (rw, rh), angle_deg = cv2.minAreaRect(pts_xy)
        long_px, short_px = max(float(rw), float(rh)), min(float(rw), float(rh))
        if long_px >= 1.65 * side_px and short_px <= 1.35 * side_px:
            n_splits = max(2, int(round(long_px / side_px)))
            rad = math.radians(float(angle_deg))
            axis = np.array([math.cos(rad), math.sin(rad)], dtype=np.float64) if rw >= rh else np.array([-math.sin(rad), math.cos(rad)], dtype=np.float64)
            proj = (xs.astype(np.float64) - cx) * axis[0] + (ys.astype(np.float64) - cy) * axis[1]
            edges = np.linspace(float(proj.min()), float(proj.max()) + 1e-6, n_splits + 1)
            subs = []
            for i in range(n_splits):
                sel = (proj >= edges[i]) & (proj < edges[i + 1])
                if int(np.count_nonzero(sel)) >= min_area:
                    sub = np.zeros_like(comp_mask)
                    sub[ys[sel], xs[sel]] = 255
                    subs.append(sub)
            if len(subs) >= 2:
                return subs

    return [comp_mask]


def propose_depth_candidates(
    depth_mm: np.ndarray,
    intrinsics: Intrinsics,
    ground_plane: GroundPlane | None,
    valid_mask: np.ndarray | None = None,
    params: OverheadParams | None = None,
) -> list[dict]:
    """纯 3D 高度带切片提议（用于无 YOLO 或混合互补模式）。"""
    params = params or OverheadParams()
    params.validate()
    if ground_plane is None:
        return []
    if depth_mm.ndim != 2 or depth_mm.dtype != np.uint16:
        raise ValueError("depth_mm must be uint16 (H, W)")
    h, w = depth_mm.shape
    if (intrinsics.width, intrinsics.height) != (w, h):
        raise ValueError("depth_mm and intrinsics size mismatch")

    clean = depth_mm if valid_mask is None else np.where(np.asarray(valid_mask, dtype=bool), depth_mm, 0).astype(np.uint16)
    points, uv = backproject(clean, intrinsics)
    if len(points) < params.min_top_points:
        return []

    heights = points @ ground_plane.normal + ground_plane.d_mm
    f_eff = math.sqrt(intrinsics.fx * intrinsics.fy)
    open_kernel = np.ones((3, 3), dtype=np.uint8)
    proposals: list[dict] = []

    tiers = (
        ("top", 1, params.depth_top_height_band_mm, float(params.top_nominal_mm)),
        ("block", 0, params.depth_block_height_band_mm, float(params.block_nominal_mm)),
    )
    for cls_name, cls_id, (h_lo, h_hi), nominal_mm in tiers:
        in_band = (heights >= float(h_lo)) & (heights <= float(h_hi))
        if params.max_object_z_mm > 0:
            in_band &= (points[:, 2] <= params.max_object_z_mm)
        if np.count_nonzero(in_band) < params.min_top_points:
            continue
        band_uv = uv[in_band]
        band_mask = np.zeros((h, w), dtype=np.uint8)
        band_mask[band_uv[:, 1], band_uv[:, 0]] = 255
        opened = cv2.morphologyEx(band_mask, cv2.MORPH_OPEN, open_kernel, iterations=1)
        if np.count_nonzero(opened) < params.min_top_points:
            opened = band_mask
        n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
        for lbl in range(1, n_cc):
            if int(cc_stats[lbl, cv2.CC_STAT_AREA]) < params.min_top_points:
                continue
            bx = int(cc_stats[lbl, cv2.CC_STAT_LEFT])
            by = int(cc_stats[lbl, cv2.CC_STAT_TOP])
            bw = int(cc_stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(cc_stats[lbl, cv2.CC_STAT_HEIGHT])
            sub_roi = (cc_labels[by:by + bh, bx:bx + bw] == lbl).astype(np.uint8) * 255
            z_med = float(np.median(depth_mm[by:by + bh, bx:bx + bw][sub_roi > 0]))
            side_px = nominal_mm * f_eff / max(1.0, z_med)
            for part in _split_merged_depth_component(sub_roi, side_px, params.min_top_points):
                ys_p, xs_p = np.nonzero(part > 0)
                if len(xs_p) < params.min_top_points:
                    continue
                x1_p = max(0, bx + int(xs_p.min()) - 4)
                y1_p = max(0, by + int(ys_p.min()) - 4)
                x2_p = min(w, bx + int(xs_p.max()) + 5)
                y2_p = min(h, by + int(ys_p.max()) + 5)
                seed_full = np.zeros((h, w), dtype=np.uint8)
                seed_full[by:by + bh, bx:bx + bw][part > 0] = 255
                proposals.append({
                    "bbox_xyxy": [x1_p, y1_p, x2_p, y2_p],
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "score": 1.0,
                    "proposal_source": "depth",
                    "seed_mask": seed_full,
                })
    return proposals


def measure_overhead_top(
    depth_mm: np.ndarray,
    intrinsics: Intrinsics,
    box: Sequence[int],
    valid_mask: np.ndarray | None = None,
    ground_plane: GroundPlane | None = None,
    params: OverheadParams | None = None,
    seed_mask: np.ndarray | None = None,
    roi_polygon: Sequence[Sequence[float]] | None = None,
) -> tuple[dict, np.ndarray]:
    """提取俯视框内最上方水平平面的 3D 几何中心、固定正方形 L-Shape 偏航角与掩码。"""
    params = params or OverheadParams()
    params.validate()
    h, w = depth_mm.shape
    x1, y1, x2, y2 = (int(round(float(v))) for v in box)
    empty_mask = np.zeros((h, w), dtype=np.uint8)
    roi_mask = None
    poly_pts = None
    if roi_polygon is not None:
        arr = np.asarray(roi_polygon, dtype=np.float64).reshape(-1, 2)
        if arr.shape[0] >= 3 and np.all(np.isfinite(arr)):
            poly_pts = arr
    if poly_pts is not None:
        pts_i = np.round(poly_pts).astype(np.int32)
        rx1 = max(0, int(pts_i[:, 0].min()))
        ry1 = max(0, int(pts_i[:, 1].min()))
        rx2 = min(w, int(pts_i[:, 0].max()) + 1)
        ry2 = min(h, int(pts_i[:, 1].max()) + 1)
        if rx2 <= rx1 or ry2 <= ry1:
            return {"status": "no_plane", "reason": "empty_bbox"}, empty_mask
        poly_roi = np.zeros((ry2 - ry1, rx2 - rx1), dtype=np.uint8)
        cv2.fillPoly(poly_roi, [pts_i - np.array([rx1, ry1], dtype=np.int32)], 255)
        ys_p, xs_p = np.nonzero(poly_roi)
        if len(xs_p) == 0:
            return {"status": "no_plane", "reason": "empty_bbox"}, empty_mask
        # 用光栅化后的实际像素半开包围盒，防止边界点 u==x2 或 v==y2 越界
        x1, y1 = rx1 + int(xs_p.min()), ry1 + int(ys_p.min())
        x2, y2 = rx1 + int(xs_p.max()) + 1, ry1 + int(ys_p.max()) + 1
        roi_mask = poly_roi[y1 - ry1:y2 - ry1, x1 - rx1:x2 - rx1] > 0
    else:
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return {"status": "no_plane", "reason": "empty_bbox"}, empty_mask

    if valid_mask is not None:
        vm_roi = np.asarray(valid_mask[y1:y2, x1:x2], dtype=bool)
        roi_mask = vm_roi if roi_mask is None else (roi_mask & vm_roi)
    if seed_mask is not None:
        sm_roi = np.asarray(seed_mask[y1:y2, x1:x2]) > 0
        roi_mask = sm_roi if roi_mask is None else (roi_mask & sm_roi)

    points, uv = _backproject_roi(depth_mm, intrinsics, x1, y1, x2, y2, roi_mask=roi_mask)
    if len(points) < params.min_top_points:
        return {"status": "no_plane", "reason": "insufficient_points", "valid_points": int(len(points))}, empty_mask

    if ground_plane is not None:
        heights = points @ ground_plane.normal + ground_plane.d_mm
        keep = heights >= params.min_object_height_mm
        if np.count_nonzero(keep) < params.min_top_points:
            return {"status": "no_plane", "reason": "below_min_object_height"}, empty_mask
        obj_pts, obj_uv = points[keep], uv[keep]
        ref_up = ground_plane.normal
        z_box_top = None
    else:
        in_range = points[:, 2] <= params.max_object_z_mm
        if np.count_nonzero(in_range) < params.min_top_points:
            return {"status": "no_plane", "reason": "beyond_max_object_z"}, empty_mask
        obj_pts, obj_uv = points[in_range], uv[in_range]
        ref_up = _nominal_ground_unit(params)
        z_box_top = float(np.percentile(obj_pts[:, 2], 5))

    frame_dead, band_dead = _border_dead_splits(depth_mm, valid_mask)
    dilate_k = np.ones((3, 3), dtype=np.uint8)
    frame_touch_full = cv2.dilate(frame_dead.astype(np.uint8) * 255, dilate_k, iterations=1)
    dead_touch_full = cv2.dilate((frame_dead | band_dead).astype(np.uint8) * 255, dilate_k, iterations=1)
    frame_touch_roi = frame_touch_full[y1:y2, x1:x2]
    dead_touch_roi = dead_touch_full[y1:y2, x1:x2]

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
    grow_cos_min = math.cos(math.radians(float(params.max_top_tilt_deg)))
    accepted: list[tuple[dict, np.ndarray]] = []
    rejected_tilts: list[tuple[float, dict]] = []
    rejected_geom: list[dict] = []

    for comp_idx in clusters_idx:
        comp_pts, comp_uv = obj_pts[comp_idx], obj_uv[comp_idx]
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
            pts_raw, uv_raw = comp_pts[recollect], comp_uv[recollect]
            if len(pts_raw) < params.min_top_points:
                continue

            cand, mask = None, None
            if (
                seed_mask is None
                and params.region_grow_pad_px > 0
                and abs(float(n_sel @ ref_up)) >= grow_cos_min
            ):
                grown = _grow_coplanar_region(
                    depth_mm, intrinsics, valid_mask, ground_plane,
                    (x1, y1, x2, y2), n_sel, d_sel, uv_raw, params,
                )
                if grown is not None:
                    g_pts, g_uv, g_roi = grown
                    g_dead = dead_touch_full[g_roi[1]:g_roi[3], g_roi[0]:g_roi[2]]
                    g_frame = frame_touch_full[g_roi[1]:g_roi[3], g_roi[0]:g_roi[2]]
                    g_cand, g_mask = _evaluate_plane_candidate(
                        g_pts, g_uv, g_roi, (h, w),
                        intrinsics, ref_up, ground_plane, g_dead, params,
                        depth_mm=depth_mm, frame_touch_roi=g_frame,
                    )
                    # 若共面生长粘连到紧贴邻块（触发超宽/高残差），回退到原始框内点云
                    if g_cand["status"] == "ok" and g_mask is not None:
                        cand, mask = g_cand, g_mask

            if cand is None:
                cand, mask = _evaluate_plane_candidate(
                    pts_raw, uv_raw, (x1, y1, x2, y2), (h, w),
                    intrinsics, ref_up, ground_plane, dead_touch_roi, params,
                    depth_mm=depth_mm, frame_touch_roi=frame_touch_roi,
                )

            if cand["status"] == "ok" and mask is not None:
                if z_box_top is not None and (float(cand["center_mm"][2]) - z_box_top) > 150.0:
                    rejected_geom.append({
                        "status": "rejected",
                        "reason": "below_foreground_top",
                        "extent_mm": cand.get("extent_mm"),
                        "fill_ratio": cand.get("fill_ratio"),
                        "tilt_deg": cand.get("tilt_deg"),
                        "obs_rect_px": cand.get("obs_rect_px"),
                        "fit_square_px": cand.get("fit_square_px"),
                        "diag_mask": mask,
                    })
                    continue
                accepted.append((cand, mask))
            else:
                reason = str(cand.get("reason", ""))
                if reason.startswith("excessive_top_tilt"):
                    rejected_tilts.append((float(cand.get("tilt_deg", 90.0)), cand))
                else:
                    rejected_geom.append(cand)

    if len(accepted) >= 2:
        accepted.sort(key=lambda item: (-item[0]["_elev_mm"], item[0]["tilt_deg"], -item[0]["inlier_count"]))
        best_cand, _ = accepted[0]
        runner_cand, _ = accepted[1]
        if (best_cand["_elev_mm"] - runner_cand["_elev_mm"]) <= params.plane_conflict_height_mm:
            max_elev = best_cand["_elev_mm"]
            top_tier = [item for item in accepted if (max_elev - item[0]["_elev_mm"]) <= params.plane_conflict_height_mm]
            box_cx, box_cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

            def _box_center_dist(item: tuple[dict, np.ndarray]) -> float:
                cx, cy, cz = item[0]["center_mm"]
                if cz <= 1e-6:
                    return 1e9
                return math.hypot(intrinsics.fx * cx / cz + intrinsics.cx - box_cx,
                                  intrinsics.fy * cy / cz + intrinsics.cy - box_cy)

            top_tier.sort(key=_box_center_dist)
            if _box_center_dist(top_tier[1]) - _box_center_dist(top_tier[0]) >= 15.0:
                chosen_cand, chosen_mask = top_tier[0]
                chosen_cand.pop("_elev_mm", None)
                return chosen_cand, chosen_mask
            union_mask = np.zeros((h, w), dtype=np.uint8)
            for _, m in top_tier:
                union_mask |= m
            top0 = top_tier[0][0]
            return {
                "status": "no_plane",
                "reason": "ambiguous_planes",
                "candidate_count": len(accepted),
                "extent_mm": top0.get("extent_mm"),
                "fill_ratio": top0.get("fill_ratio"),
                "tilt_deg": top0.get("tilt_deg"),
                "obs_rect_px": top0.get("obs_rect_px"),
                "fit_square_px": top0.get("fit_square_px"),
                "diag_mask": union_mask,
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
        _, min_diag = min(rejected_tilts, key=lambda item: item[0])
        diag = dict(min_diag)
        diag["status"] = "no_plane"
        return diag, empty_mask
    return {"status": "no_plane", "reason": "no_valid_plane"}, empty_mask


def evaluate_suction_clearance(
    depth_mm: np.ndarray,
    intrinsics: Intrinsics,
    cand: dict,
    valid_mask: np.ndarray | None = None,
    params: OverheadParams | None = None,
) -> dict:
    """评估吸盘正上方圆柱净空与中心接触质量，输出 graspable 与障碍占比。"""
    params = params or OverheadParams()
    params.validate()
    if cand.get("status") != "ok":
        return {"graspable": False, "clearance_obstacle_ratio": 1.0}

    h, w = depth_mm.shape
    c_mm = np.asarray(cand["center_mm"], dtype=np.float64)
    normal = np.asarray(cand["normal"], dtype=np.float64)
    normal = normal / max(1e-9, float(np.linalg.norm(normal)))
    if normal[2] > 0:
        normal = -normal
    d_plane = float(-normal @ c_mm)
    support_ratio = float(cand.get("center_support_ratio", 1.0))

    iu, iv, z_exp, total_disc = _project_disc_to_plane(
        c_mm, normal, d_plane, intrinsics, float(params.suction_clearance_radius_mm)
    )
    if total_disc == 0:
        obs_ratio = 1.0
    else:
        inside = (iu >= 0) & (iu < w) & (iv >= 0) & (iv < h)
        blocked = int(np.count_nonzero(~inside))
        if np.any(inside):
            iu_in, iv_in, z_in = iu[inside], iv[inside], z_exp[inside]
            z_obs = depth_mm[iv_in, iu_in].astype(np.float64)
            ok_obs = z_obs > 0
            if valid_mask is not None:
                ok_obs &= np.asarray(valid_mask[iv_in, iu_in], dtype=bool)
            higher = ok_obs & (z_obs < z_in - float(params.suction_obstacle_margin_mm))
            blocked += int(np.count_nonzero(higher))
        obs_ratio = float(blocked / total_disc)

    graspable = (
        obs_ratio <= float(params.clearance_max_obstacle_ratio)
        and support_ratio >= float(params.min_center_support_ratio)
    )
    return {
        "graspable": bool(graspable),
        "clearance_obstacle_ratio": float(obs_ratio),
    }


def resolve_target_state(
    physical_class: str,
    color_layout: str,
    mapping: dict[str, int] | None = None,
) -> tuple[int, str]:
    """把物理尺寸类别与俯视颜色排布映射为精简吸盘状态编号。"""
    table = mapping or DEFAULT_TARGET_STATE_MAPPING
    if color_layout == "unknown":
        key = "unknown"
    elif color_layout.startswith("split_"):
        key = "top_split"
    elif color_layout == "red_only":
        key = "block_red" if physical_class == "block" else "top_red"
    elif color_layout == "blue_only":
        key = "block_blue" if physical_class == "block" else "top_blue"
    else:
        key = "unknown"

    if key in table:
        return int(table[key]), key
    if "unknown" in table:
        return int(table["unknown"]), f"unmapped:{key}"
    return 0, f"unmapped:{key}"


def _dedup_candidates_xy(
    indexed_objs: list[tuple[int, dict]],
    dedup_xy_mm: float,
    use_height: bool,
    conflict_height_mm: float,
) -> tuple[list[tuple[int, dict]], list[int]]:
    """按 3D 水平中心距聚簇去重，避免同一物理物块重复输出。"""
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
    """对地面吸盘目标做 3D 去重、高度门控、双偏航角融合并按可吸优先与左右顺序输出。"""
    params = params or OverheadParams()
    params.validate()
    mapping = ground_state_mapping or DEFAULT_TARGET_STATE_MAPPING

    decisions = [
        {
            "role": None,
            "assigned_slot": None,
            "rejected_reason": (None if obj.get("status") == "ok" else obj.get("reason", "rejected")),
        }
        for obj in objects
    ]
    valid_objs = [(idx, dict(obj, _orig_idx=idx)) for idx, obj in enumerate(objects) if obj.get("status") == "ok"]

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

    ground_candidates: list[dict] = []
    for idx, obj in valid_objs:
        if use_height:
            h_mm = float(obj["height_above_ground_mm"])
            if h_mm < params.ground_min_height_mm:
                decisions[idx]["rejected_reason"] = "below_ground_min_height"
                continue
            if params.max_ground_height_mm > 0 and h_mm > params.max_ground_height_mm:
                decisions[idx]["rejected_reason"] = "above_max_ground_height"
                continue
        obj["role"] = "ground_target"
        decisions[idx]["role"] = "ground_target"
        ground_candidates.append(obj)

    ranked = sorted(
        ground_candidates,
        key=lambda obj: (
            0 if bool(obj.get("graspable", True)) else 1,
            float(obj["center_mm"][0]),
            math.hypot(float(obj["center_mm"][0]), float(obj["center_mm"][1])),
            float(obj.get("edge_rms_mm", 0.0)),
        ),
    )
    for rank_idx, obj in enumerate(ranked):
        decisions[obj["_orig_idx"]]["assigned_slot"] = f"target_{rank_idx}"

    def _pack_target(obj: dict) -> dict:
        extent = obj.get("extent_mm") or [0.0, 0.0]
        mean_side = 0.5 * (float(extent[0]) + float(extent[1])) if extent[0] > 0 else 0.0
        layout = str(obj.get("color_layout") or "unknown")
        nominal_mm = obj.get("nominal_size_mm")
        if layout.startswith("split_"):
            physical_class = "top"
        elif nominal_mm is not None and float(nominal_mm) > 0:
            physical_class = "block" if float(nominal_mm) > params.size_split_mm else "top"
        elif mean_side > 0:
            physical_class = "block" if mean_side > params.size_split_mm else "top"
        else:
            physical_class = str(obj.get("class_name") or "block")

        state_id, label = resolve_target_state(physical_class, layout, mapping)
        geom_yaw = fold_square_yaw(float(obj.get("yaw_rad", 0.0)))
        color_angle = obj.get("color_angle_deg")
        if layout.startswith("split_") and color_angle is not None:
            yaw_rad = resolve_directed_yaw(geom_yaw, float(color_angle))
        else:
            yaw_rad = geom_yaw

        cx, cy, cz = (float(v) / 1000.0 for v in obj["center_mm"])
        return {
            "state": state_id,
            "label": label,
            "physical_class": physical_class,
            "center_m": [cx, cy, cz],
            "yaw_rad": float(yaw_rad),
            "geom_yaw_rad": float(geom_yaw),
            "graspable": bool(obj.get("graspable", True)),
            "tilt_deg": float(obj.get("tilt_deg", 0.0)),
            "edge_rms_mm": float(obj.get("edge_rms_mm", 0.0)),
            "clearance_obstacle_ratio": float(obj.get("clearance_obstacle_ratio", 0.0)),
            "confidence": float(obj.get("score", 0.0)),
            "color_layout": layout,
            "color_angle_deg": color_angle,
            "height_above_ground_m": (
                None if obj.get("height_above_ground_mm") is None
                else float(obj["height_above_ground_mm"]) / 1000.0
            ),
            "extent_mm": extent,
        }

    return {
        "targets": [_pack_target(obj) for obj in ranked],
        "decisions": decisions,
        "params": asdict(params),
    }

"""俯视吸盘机械臂 RGB-D 多帧处理管线：校正、中值降噪、3D 偏航角、判色与吸盘净空。"""

from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import time
import uuid

import cv2
import numpy as np
import yaml

from vision.depth import Intrinsics
from vision.depth.arm_overhead import (
    DEFAULT_TARGET_STATE_MAPPING,
    OverheadParams,
    build_inner_square_mask,
    classify_overhead_scene,
    estimate_ground_plane,
    evaluate_suction_clearance,
    fold_square_yaw,
    measure_overhead_top,
    merge_burst_detections,
    project_plane_square_px,
    propose_depth_candidates,
    resolve_directed_yaw,
    temporal_median_depth,
)
from vision.depth.rgbd import RgbdRectifier
from vision.yolo import YoloDetector, YoloObbDetector
from vision.yolo.color_check import judge_overhead_layout
from vision.yolo.pipeline import ColorConfig

from .arm_render import colorize_depth, render_arm_result
from .color_config import load_color_config
from .image_decode import image_array


def checked_detector(weights, imgsz, conf, iou, classes, names, max_detections,
                     model_type='detect'):
    """预热并核对支持的 ONNX 输出，缺模型/类名/不匹配维度均明确失败。"""
    path = Path(weights).expanduser()
    if not path.is_file():
        raise ValueError(f'model not found: {path}')
    task = str(model_type or 'detect').strip().lower()
    if task not in ('detect', 'obb'):
        raise ValueError(f'model_type must be detect/obb, got {model_type!r}')
    detector_cls = YoloObbDetector if task == 'obb' else YoloDetector
    detector = detector_cls(
        str(path), imgsz=imgsz, conf=conf, iou=iou,
        classes=classes, class_names=names, max_detections=max_detections,
    )
    detector.detect(np.zeros((imgsz, imgsz, 3), np.uint8))
    class_map = dict(enumerate(names)) if names else detector._names
    if not class_map or sorted(class_map) != list(range(len(class_map))):
        raise ValueError('provide complete class_names or compatible model class metadata')
    shape = tuple(detector._net.forward().shape)
    channels = (5 if task == 'obb' else 4) + len(class_map)
    candidates = sum((imgsz // stride) ** 2 for stride in (8, 16, 32))
    if shape not in ((1, channels, candidates), (1, candidates, channels)):
        raise ValueError(
            f'unsupported ONNX output {shape}; require dense '
            f'{"4+nc+angle" if task == "obb" else "4+nc"}, N={candidates}')
    if classes and any(c not in class_map for c in classes):
        raise ValueError('requested class id absent from model')
    metadata = {
        'path': str(path.resolve()),
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'imgsz': imgsz, 'conf': conf, 'iou': iou, 'classes': classes,
        'class_names': class_map, 'output_shape': shape,
        'output_layout': ('dense_yolo_obb_4_plus_nc_plus_angle_strides_8_16_32'
                          if task == 'obb' else 'dense_yolo_4_plus_nc_strides_8_16_32'),
        'model_type': task, 'backend': 'opencv_cpu',
    }
    return detector, metadata


def info_dict(msg):
    """提取不包含逐帧变化时间戳的相机内参快照。"""
    roi = getattr(msg, 'roi', None)
    if (
        getattr(msg, 'binning_x', 0) > 1
        or getattr(msg, 'binning_y', 0) > 1
        or (
            roi and (
                roi.x_offset or roi.y_offset
                or roi.width not in (0, msg.width)
                or roi.height not in (0, msg.height)
            )
        )
    ):
        raise ValueError('binned or cropped CameraInfo not supported')
    return {
        'width': int(msg.width), 'height': int(msg.height),
        'frame_id': str(msg.header.frame_id),
        'distortion_model': str(msg.distortion_model),
        'k': [float(v) for v in msg.k], 'd': [float(v) for v in msg.d],
        'r': [float(v) for v in msg.r], 'p': [float(v) for v in msg.p],
    }


def load_arm_config(path: str | Path) -> tuple[dict[str, int], OverheadParams, dict, ColorConfig, dict]:
    """读取 configs/arm_vision.yaml，校验状态映射表、吸盘几何参数与 HSV 阈值。"""
    cfg_path = Path(path).expanduser().resolve()
    with cfg_path.open(encoding='utf-8') as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise ValueError(f'{cfg_path}: expected a YAML mapping')

    raw_mapping = raw.get('target_state_mapping')
    if raw_mapping is None:
        raw_mapping = raw.get('ground_state_mapping')
    if raw_mapping is None:
        mapping = dict(DEFAULT_TARGET_STATE_MAPPING)
    else:
        if not isinstance(raw_mapping, dict) or not raw_mapping:
            raise ValueError(f'{cfg_path}: target_state_mapping must be a non-empty mapping')
        mapping = {}
        for k, v in raw_mapping.items():
            iv = int(v)
            if not 0 <= iv <= 255:
                raise ValueError(f'{cfg_path}: target_state_mapping[{k!r}]={iv} must be in 0..255')
            mapping[str(k)] = iv

    ov = dict(raw.get('overhead') or {})
    meter_to_mm = (
        ('ground_min_height_m', 'ground_min_height_mm'),
        ('max_ground_height_m', 'max_ground_height_mm'),
        ('min_object_height_m', 'min_object_height_mm'),
        ('nominal_ground_z_m', 'nominal_ground_z_mm'),
        ('max_object_z_m', 'max_object_z_mm'),
    )
    for m_key, mm_key in meter_to_mm:
        if m_key in ov:
            ov[mm_key] = float(ov.pop(m_key)) * 1000.0
    if 'nominal_ground_normal' in ov:
        norm_seq = ov.pop('nominal_ground_normal')
        if not isinstance(norm_seq, (list, tuple)) or len(norm_seq) != 3:
            raise ValueError(f'{cfg_path}: nominal_ground_normal must be a 3-element list')
        ov['nominal_ground_normal'] = tuple(float(v) for v in norm_seq)
    for band_key in ('depth_top_height_band_mm', 'depth_block_height_band_mm'):
        if band_key in ov:
            seq = ov.pop(band_key)
            if not isinstance(seq, (list, tuple)) or len(seq) != 2:
                raise ValueError(f'{cfg_path}: {band_key} must be a 2-element list')
            ov[band_key] = (float(seq[0]), float(seq[1]))
    params = OverheadParams(**ov)
    params.validate()

    cl = dict(raw.get('color_layout') or {})
    thresh_ref = str(cl.pop('color_thresholds_file', 'configs/color_thresholds.yaml'))
    thresh_path = Path(thresh_ref).expanduser()
    if not thresh_path.is_absolute() and not thresh_path.is_file():
        candidate = cfg_path.parent / thresh_path.name
        if candidate.is_file():
            thresh_path = candidate
    thresholds, color_cfg = load_color_config(thresh_path.resolve())
    layout_cfg = {
        'color_thresholds_path': str(thresh_path.resolve()),
        'single_color_other_max': float(cl.get('single_color_other_max', 0.12)),
        'axis_min_sep': float(cl.get('axis_min_sep', 0.10)),
    }
    return mapping, params, thresholds, color_cfg, layout_cfg


class ArmPipeline:
    """持有单个 YOLO 检测器（depth_only 时可为空）与彩深校正器，仅在工作线程调用。"""

    def __init__(
        self,
        detector,
        params: OverheadParams | None = None,
        thresholds: dict | None = None,
        color_cfg: ColorConfig | None = None,
        ground_state_mapping: dict[str, int] | None = None,
        layout_cfg: dict | None = None,
    ):
        self.detector = detector
        self.params = params or OverheadParams()
        self.params.validate()
        if self.detector is None and self.params.proposal_mode != 'depth_only':
            raise ValueError(f'detector is required when proposal_mode={self.params.proposal_mode!r}')
        self.thresholds = thresholds
        self.color_cfg = color_cfg or ColorConfig()
        self.color_cfg.validate()
        self.mapping = dict(ground_state_mapping or DEFAULT_TARGET_STATE_MAPPING)
        self.layout_cfg = dict(layout_cfg or {})
        self.rectifier = RgbdRectifier()

    def update_params(self, params: OverheadParams) -> None:
        """热更新几何参数（供现场一键标定桌面后即时生效，无需重启节点）。"""
        params.validate()
        self.params = params

    def __call__(self, job: dict) -> dict:
        """处理一次触发连拍（1~N 对 RGB-D 图对），返回吸盘目标定位、偏航角与可视化数据。"""
        params = self.params
        pairs = job['pairs']
        ci = job['ci']
        di = job['di']
        if not pairs:
            raise ValueError('job pairs must not be empty')

        t0 = time.monotonic()
        rect_colors = []
        rect_depths = []
        valid_masks = []
        pinhole_k = None
        for pair in pairs:
            color = image_array(pair.color.payload)
            depth = image_array(pair.depth.payload, depth=True)
            for frame, info in ((pair.color, ci), (pair.depth, di)):
                if frame.payload.header.frame_id != info['frame_id']:
                    raise ValueError('Image frame differs from CameraInfo')
            rc, rd, vm, pk = self.rectifier.apply_pair(color, depth, ci, di)
            rect_colors.append(rc)
            rect_depths.append(rd)
            valid_masks.append(vm)
            pinhole_k = pk

        rep_idx = len(pairs) // 2
        rep_pair = pairs[rep_idx]
        rep_color = rect_colors[rep_idx]
        valid_mask = valid_masks[rep_idx]
        fused_depth = temporal_median_depth(
            rect_depths,
            min_valid_ratio=params.min_burst_valid_ratio,
            min_depth_mm=params.min_depth_mm,
            max_depth_mm=params.max_depth_mm,
        )
        t1 = time.monotonic()

        h, w = fused_depth.shape
        k = Intrinsics.from_camera_info(pinhole_k, w, h)
        proposal_mode = params.proposal_mode

        yolo_consensus = []
        if proposal_mode in ('yolo_roi', 'hybrid') and self.detector is not None:
            per_frame_dets = []
            for img in rect_colors:
                dets = self.detector.detect(img)
                per_frame_dets.append([
                    {
                        'bbox_xyxy': list(d.bbox_xyxy),
                        'class_id': int(d.class_id),
                        'class_name': str(d.class_name),
                        'score': float(d.score),
                        'proposal_source': 'yolo',
                        'obb_xyxyxyxy': (
                            [list(pt) for pt in d.obb_xyxyxyxy]
                            if getattr(d, 'obb_xyxyxyxy', None)
                            else None
                        ),
                    }
                    for d in dets
                ])
            yolo_consensus = merge_burst_detections(
                per_frame_dets,
                suppress_iou_thresh=params.dedup_box_iou,
                contain_thresh=params.dedup_box_contain,
            )
            for d in yolo_consensus:
                d['proposal_source'] = 'yolo'
        t2 = time.monotonic()

        ground_plane = estimate_ground_plane(
            fused_depth,
            k,
            [d['bbox_xyxy'] for d in yolo_consensus],
            valid_mask,
            params,
        )

        depth_warning = None
        if proposal_mode == 'depth_only':
            if ground_plane is None:
                consensus = []
                depth_warning = 'no_ground_plane_for_depth_proposal'
            else:
                consensus = propose_depth_candidates(fused_depth, k, ground_plane, valid_mask, params)
        elif proposal_mode == 'hybrid':
            depth_props = (
                propose_depth_candidates(fused_depth, k, ground_plane, valid_mask, params)
                if ground_plane is not None
                else []
            )
            consensus = list(yolo_consensus) + list(depth_props)
        else:
            consensus = yolo_consensus

        hsv = cv2.cvtColor(rep_color, cv2.COLOR_BGR2HSV)
        single_max = float(self.layout_cfg.get('single_color_other_max', 0.12))
        axis_sep = float(self.layout_cfg.get('axis_min_sep', 0.10))

        objects = []
        for det in consensus:
            meas, top_mask = measure_overhead_top(
                fused_depth,
                k,
                det['bbox_xyxy'],
                valid_mask,
                ground_plane,
                params,
                seed_mask=det.get('seed_mask'),
                roi_polygon=det.get('obb_xyxyxyxy'),
            )
            diag_mask = meas.pop('diag_mask', None)
            clearance = None
            mask_arg = None
            inner_square_px = None
            if meas['status'] == 'ok':
                clearance = evaluate_suction_clearance(
                    fused_depth, k, meas, valid_mask, params
                )
                mask_arg = build_inner_square_mask(
                    top_mask,
                    k,
                    meas['center_mm'],
                    meas['normal'],
                    meas['plane_axes'],
                    meas['yaw_rad'],
                    meas['nominal_size_mm'],
                    inner_scale=params.inner_mask_scale,
                )
                inner_square_px = project_plane_square_px(
                    meas['center_mm'],
                    meas['plane_axes'],
                    meas['yaw_rad'],
                    float(meas['nominal_size_mm']) * float(params.inner_mask_scale),
                    k,
                )
            if self.thresholds is not None:
                verdict = judge_overhead_layout(
                    hsv,
                    tuple(det['bbox_xyxy']),
                    self.thresholds,
                    mask=mask_arg,
                    min_saturation=self.color_cfg.min_saturation,
                    min_value=self.color_cfg.min_value,
                    hit_ratio_min=self.color_cfg.hit_ratio_min,
                    ignore_border_px=self.color_cfg.ignore_border_px,
                    min_valid_pixels=self.color_cfg.min_valid_pixels,
                    single_color_other_max=single_max,
                    axis_min_sep=axis_sep,
                )
                layout = verdict.layout
                angle_deg = verdict.angle_deg
                color_reason = verdict.reason
                color_red_ratio = float(verdict.red_ratio)
                color_blue_ratio = float(verdict.blue_ratio)
                color_valid_pixels = int(verdict.valid_pixels)
            else:
                layout = 'unknown'
                angle_deg = None
                color_reason = 'no_thresholds'
                color_red_ratio = None
                color_blue_ratio = None
                color_valid_pixels = 0

            center_px = None
            if meas.get('center_mm') is not None:
                cx, cy, cz = meas['center_mm']
                if cz > 0:
                    center_px = [k.fx * cx / cz + k.cx, k.fy * cy / cz + k.cy]

            obj_entry = {
                **meas,
                'bbox_xyxy': det['bbox_xyxy'],
                'obb_xyxyxyxy': det.get('obb_xyxyxyxy'),
                'class_id': det['class_id'],
                'class_name': det['class_name'],
                'score': det['score'],
                'proposal_source': det.get('proposal_source', 'yolo'),
                'color_layout': layout,
                'color_angle_deg': angle_deg,
                'color_reason': color_reason,
                'color_red_ratio': color_red_ratio,
                'color_blue_ratio': color_blue_ratio,
                'color_valid_pixels': color_valid_pixels,
                'center_px': center_px,
                'inner_square_px': inner_square_px,
                'top_mask': top_mask,
                'diag_mask': diag_mask,
            }
            if clearance is not None:
                obj_entry.update(clearance)
            if meas['status'] == 'ok':
                geom_yaw = fold_square_yaw(float(meas['yaw_rad']))
                obj_entry['output_yaw_rad'] = (
                    resolve_directed_yaw(geom_yaw, angle_deg)
                    if layout.startswith('split_') and angle_deg is not None
                    else geom_yaw
                )
            objects.append(obj_entry)

        scene = classify_overhead_scene(
            objects,
            params,
            self.mapping,
            has_ground_plane=(ground_plane is not None),
        )
        if depth_warning is not None:
            scene['warning'] = depth_warning
        for obj, dec in zip(objects, scene.get('decisions', [])):
            obj['role'] = dec.get('role')
            obj['assigned_slot'] = dec.get('assigned_slot')
            if dec.get('rejected_reason'):
                obj['rejected_reason'] = dec['rejected_reason']
        t3 = time.monotonic()

        return {
            'capture_id': job.get('capture_id', 0),
            'trigger_mode': job.get('trigger_mode', 'trigger'),
            'burst_count': len(pairs),
            'pair': {
                'color_stamp_ns': rep_pair.color.stamp_ns,
                'depth_stamp_ns': rep_pair.depth.stamp_ns,
                'dt_ms': (rep_pair.depth.stamp_ns - rep_pair.color.stamp_ns) / 1e6,
                'epoch': rep_pair.epoch,
            },
            'received': rep_pair.received,
            'image': rep_color,
            'depth': fused_depth,
            'valid_mask': valid_mask,
            'intrinsics': {
                'fx': float(k.fx),
                'fy': float(k.fy),
                'cx': float(k.cx),
                'cy': float(k.cy),
                'width': int(k.width),
                'height': int(k.height),
            },
            'ci': ci,
            'di': di,
            'ground_plane': None if ground_plane is None else {
                'normal': ground_plane.normal.tolist(),
                'd_mm': ground_plane.d_mm,
                'inlier_ratio': ground_plane.inlier_ratio,
                'source': ground_plane.source,
            },
            'objects': objects,
            'scene': scene,
            'timing_ms': {
                'rectify_median': (t1 - t0) * 1000.0,
                'inference': (t2 - t1) * 1000.0,
                'geometry_color': (t3 - t2) * 1000.0,
                'total': (t3 - t0) * 1000.0,
            },
        }


def save_arm_snapshot(root: Path, result: dict, shown: np.ndarray, metadata: dict) -> Path:
    """保存触发快照：原始融合深度/彩图、叠加图与完整结果 JSON。"""
    path = Path(root) / (datetime.now().strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:8])
    path.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(path / 'pair.npz', color=result['image'], depth=result['depth'])
    for name, img in (('rectified.png', result['image']), ('overlay.png', shown)):
        if not cv2.imwrite(str(path / name), img):
            raise OSError(f'cannot save {name}')
    clean_objs = [
        {k: v for k, v in obj.items() if k not in ('top_mask', 'diag_mask')}
        for obj in result['objects']
    ]
    payload = {
        **metadata,
        'pair': result['pair'],
        'burst_count': result['burst_count'],
        'intrinsics': result.get('intrinsics'),
        'ground_plane': result['ground_plane'],
        'scene': result['scene'],
        'objects': clean_objs,
        'timing_ms': result['timing_ms'],
    }
    (path / 'result.json').write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
        encoding='utf-8',
    )
    return path

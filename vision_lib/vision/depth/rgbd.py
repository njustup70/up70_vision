"""RGB-D 像素网格检查与彩色校正，不依赖 ROS、检测器或文件读取。

用大白话说
    对齐深度和原始彩色可能使用不同畸变网格；先把彩色采样到深度网格，
    然后才能按同一像素框取深度。映射缓存只保留一组内参，变化时重建。
"""
import cv2
import numpy as np


def validate_images(color, depth, ci, di):
    """检查同尺寸 BGR/毫米 uint16 图及两路 CameraInfo 的几何约定。"""
    if color.dtype != np.uint8 or color.ndim != 3 or color.shape[2] != 3:
        raise ValueError('color must be uint8 BGR')
    if depth.dtype != np.uint16 or depth.ndim != 2 or color.shape[:2] != depth.shape:
        raise ValueError('depth must be same-size uint16 mm')
    h, w = depth.shape
    for info in (ci, di):
        if (info.get('width'), info.get('height')) != (w, h):
            raise ValueError('image and CameraInfo dimensions differ')
    if not ci.get('frame_id') or ci['frame_id'] != di.get('frame_id'):
        raise ValueError('color and aligned depth must share optical frame')


def _parse_camera_geom(info, require_zero_dist=False):
    """解析并校验单路 CameraInfo 几何字典，返回 (K(3x3), dist(1D), model)。"""
    k = np.asarray(info['k'], dtype=np.float64).reshape(3, 3)
    d = np.asarray(info.get('d', [0.0] * 5), dtype=np.float64).reshape(-1)
    if (not np.isfinite(k).all() or not np.isfinite(d).all() or
            k[0, 0] <= 0 or k[1, 1] <= 0):
        raise ValueError('invalid camera calibration')
    model = info.get('distortion_model', 'plumb_bob')
    if model not in ('plumb_bob', 'rational_polynomial'):
        raise ValueError('require plumb_bob/rational_polynomial distortion model')
    if model == 'rational_polynomial' and d.size == 9 and abs(d[8]) <= 1e-12:
        d = d[:8]
    if d.size not in (4, 5, 8, 12, 14):
        raise ValueError(f'unsupported distortion length: {d.size}')
    if require_zero_dist and np.any(np.abs(d) > 1e-12):
        raise ValueError('require plumb_bob/rational_polynomial color and zero-distortion aligned depth')
    return k, d, model


class ColorRectifier:
    """缓存彩色到深度网格的采样表；valid 掩码排除采样涉及图外的像素。"""

    def __init__(self):
        """空缓存；不预设某台相机内参或图像分辨率。"""
        self._key = None
        self._maps = None
        self._valid = None

    def apply(self, color, ci, di):
        """返回校正 BGR 与只读有效掩码；深度不插值，不修改输入图。"""
        h, w = color.shape[:2]
        kc, distortion, _ = _parse_camera_geom(ci)
        kd, _, _ = _parse_camera_geom(di, require_zero_dist=True)
        key = (h, w, tuple(kc.flat), tuple(kd.flat), tuple(distortion))
        if key != self._key:
            self._maps = cv2.initUndistortRectifyMap(kc, distortion, None, kd, (w, h), cv2.CV_32FC1)
            self._valid = cv2.remap(np.full((h, w), 255, np.uint8), *self._maps,
                                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) == 255
            self._valid.setflags(write=False)
            self._key = key
        return cv2.remap(color, *self._maps, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT), self._valid


class RgbdRectifier:
    """同时支持 Orbbec 零畸变 D2C 与 RealSense D435i 同网对齐彩深图的校正器。"""

    def __init__(self):
        """空缓存；兼容深度无畸变或彩深共用同一畸变网格的输入。"""
        self._key = None
        self._color_maps = None
        self._depth_maps = None
        self._valid = None

    def apply_pair(self, color, depth, ci, di):
        """返回零畸变针孔网格下的 (color_bgr, depth_mm, valid_mask, pinhole_k_list)。"""
        validate_images(color, depth, ci, di)
        h, w = depth.shape
        kc, dc, mc = _parse_camera_geom(ci)
        kd, dd, md = _parse_camera_geom(di)
        depth_zero_dist = bool(np.all(np.abs(dd) <= 1e-12))

        if not depth_zero_dist:
            if mc != md or not np.allclose(kc, kd, atol=1e-6) or (
                    dc.size != dd.size or not np.allclose(dc, dd, atol=1e-6)):
                raise ValueError('aligned depth with non-zero distortion must match color CameraInfo')

        key = (h, w, tuple(kc.flat), tuple(kd.flat), tuple(dc), tuple(dd), depth_zero_dist)
        if key != self._key:
            if depth_zero_dist:
                maps = cv2.initUndistortRectifyMap(kc, dc, None, kd, (w, h), cv2.CV_32FC1)
                self._color_maps = maps
                self._depth_maps = None
                valid = cv2.remap(np.full((h, w), 255, np.uint8), *maps,
                                  cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) == 255
            else:
                maps = cv2.initUndistortRectifyMap(kd, dd, None, kd, (w, h), cv2.CV_32FC1)
                self._color_maps = maps
                self._depth_maps = maps
                valid = cv2.remap(np.full((h, w), 255, np.uint8), *maps,
                                  cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) == 255
            valid.setflags(write=False)
            self._valid = valid
            self._key = key

        rect_color = cv2.remap(color, *self._color_maps, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT)
        if self._depth_maps is None:
            rect_depth = depth
        else:
            # 深度图必须走最近邻采样，禁止双线性插值产生跨边界假深度。
            rect_depth = cv2.remap(depth, *self._depth_maps, cv2.INTER_NEAREST,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return rect_color, rect_depth, self._valid, kd.reshape(-1).tolist()


def rectified_color_and_mask(color, ci, di):
    """兼容离线单次调用，返回校正 BGR 与有效掩码。"""
    return ColorRectifier().apply(color, ci, di)

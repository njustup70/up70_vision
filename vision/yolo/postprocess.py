"""检出后的闸门：把"不像目标"的框丢掉，压误检。

用大白话说
    模型只学过两类东西（block / top），它没有办法表达"这里是红蓝的东西、但它不是方块"。
    场地里的红蓝海报、门框、地面反光、桌沿都会被它当成方块报出来。补拍新场地的照片
    解决不了这个问题（场地是拍不完的），所以先在推理之后加闸门：把明显不像目标的框丢掉。

三条规则（各自独立开关，都在 `configs/default.yaml` 的 `postprocess` 段）
    1. `drop_edge_fragments`（纯几何）：贴着画面边缘 + 面积很小 + 细长 —— 背景碎片。
    2. `drop_non_square_color`（要像素）：框里"调色板颜色"的连通域不像一块实心方
       —— 斜条、反光、镂空花纹、门框这类"有颜色但形状不对"的东西。
    3. `drop_off_palette`（要像素）：框里几乎没有阈值表里的颜色 —— 木色门框、
       橙色/肤色物体这类"有色、但不属于我们要的那几种颜色"的东西。

    注意规则 2/3 的边界：**红蓝海报是规整矩形，规则 2 挡不住它**；规则 3 也挡不住
    （海报本来就是红蓝）。那类"大块的红蓝非目标物"只能靠补负样本训练，或用深度/已知
    物理尺寸换算绝对尺寸来裁决（见 `knowledge/docs/YOLO2D数据泄漏与尺寸歧义.md` 3.5）。

为什么分三条、不合成一条
    它们防的是不同来源的误检，代价也不同。实测（v4 / `data/yolo_real_v5` test 52 图 /
    165 框 / conf 0.45）：

        不过滤                                   TP 155  FP 6  FN 10  P 0.963  R 0.939
        drop_edge_fragments（原规则）             TP 153  FP 4  FN 12  P 0.975  R 0.927
        drop_non_square_color（新，面积≥2%免检）   TP 151  FP 1  FN 14  P 0.993  R 0.915
        drop_off_palette（新，红蓝合计≥0.5）       TP 150  FP 3  FN 15  P 0.980  R 0.909

    三条一起开并不会更好：规则 2 + 3 叠起来是 TP 148 / FP 1 / R 0.897，F1 反而降。
    所以默认只开 1 和 2；3 留着当现场排查的开关（现场误检若是"非目标色的物体"再开）。

怎么关
    `configs/default.yaml` 里把对应开关设成 false，或命令行
    `--set postprocess.drop_non_square_color=false`。

谁在用
    `yolo/pipeline.process_frame`（CLI/API/HTTP 服务共用）、`cli/live.py`（实时窗口）。
    实时窗口与管线都必须在这里过滤，否则同一段视频在两条链路上结论不一致。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..types import Detection, clip_bbox, is_marker
from .color_check import ColorConfig, mask_for_segments, valid_pixel_mask

#: 判定"贴边"时允许的像素余量（框边落在这几像素内就算贴边）
DEFAULT_EDGE_MARGIN_PX = 2
#: 碎片面积占整图比例的上限（0.02 = 2%）
DEFAULT_FRAGMENT_AREA_RATIO = 0.02
#: 正常目标的宽高比区间；超出这个区间算"细长"
DEFAULT_ASPECT_MIN = 0.5
DEFAULT_ASPECT_MAX = 1.8

#: 面积占比超过它就不再做"方形"检查（近处大目标不二审，避免斜视被误杀）
DEFAULT_SQUARE_AREA_RATIO = 0.02
#: 颜色掩膜最小外接矩形的 短边/长边；实心方块接近 1，斜条/碎片明显偏小
DEFAULT_SQUARE_MIN_ASPECT = 0.65
#: 颜色掩膜最大连通域面积 / 框面积；实心方块接近 1，镂空/散射的图案很低
DEFAULT_SQUARE_MIN_EXTENT = 0.45
#: 调色板命中率下限（框内有效像素中，属于阈值表颜色的比例）
DEFAULT_PALETTE_MIN_RATIO = 0.5

#: 最小的框边长（像素）：比这更小的框算不出可靠形状，规则直接放行（宁可漏杀）
MIN_EVALUABLE_SIDE_PX = 8
#: 掩膜闭运算核边长：把判色噪点连起来，否则一块纯色目标会被打成许多碎片
DEFAULT_MORPH_KERNEL = 5


@dataclass(frozen=True)
class ColorShapeStats:
    """一个框的"颜色形状"统计量（判定它像不像一块实心色块）。

    :param aspect: 颜色掩膜最小外接矩形的 短边/长边，∈[0,1]；实心方 ≈ 1
    :param extent: 颜色掩膜最大连通域面积 / 框面积，∈[0,1]；实心方 ≈ 0.6~0.8
                   （方块斜视时只看到两面，天然到不了 1）
    :param palette_ratio: 调色板命中率 = 命中像素 / 有效像素（分母不含灰黑白背景）
    :param valid_pixels: 有效像素数（饱和度和亮度都达标的像素）
    :param mask_pixels: 命中调色板的像素数
    """

    aspect: float
    extent: float
    palette_ratio: float
    valid_pixels: int
    mask_pixels: int


@dataclass
class PostprocessConfig:
    """检出后过滤参数（来自 configs/default.yaml 的 `postprocess` 段）。

    :param drop_edge_fragments: 丢掉"贴边 + 小 + 细长"的框（纯几何，不看像素）
    :param edge_margin_px: 判定贴边的像素余量
    :param fragment_area_ratio: 碎片面积占整图比例的上限
    :param fragment_aspect_min/max: 正常目标的宽高比区间，超出算细长
    :param drop_non_square_color: 丢掉"面积小、但框内颜色不像实心方"的框（要像素）
    :param square_area_ratio: 面积占比达到它就免检（近处大目标不二审）
    :param square_min_aspect: 颜色掩膜短/长边比的下限
    :param square_min_extent: 颜色掩膜连通域面积/框面积的下限
    :param drop_off_palette: 丢掉"框内几乎没有调色板颜色"的框（要像素）
    :param palette_min_ratio: 调色板命中率下限
    """

    drop_edge_fragments: bool = False
    edge_margin_px: int = DEFAULT_EDGE_MARGIN_PX
    fragment_area_ratio: float = DEFAULT_FRAGMENT_AREA_RATIO
    fragment_aspect_min: float = DEFAULT_ASPECT_MIN
    fragment_aspect_max: float = DEFAULT_ASPECT_MAX

    drop_non_square_color: bool = False
    square_area_ratio: float = DEFAULT_SQUARE_AREA_RATIO
    square_min_aspect: float = DEFAULT_SQUARE_MIN_ASPECT
    square_min_extent: float = DEFAULT_SQUARE_MIN_EXTENT

    drop_off_palette: bool = False
    palette_min_ratio: float = DEFAULT_PALETTE_MIN_RATIO

    @property
    def needs_pixels(self) -> bool:
        """这两条规则要看 HSV 图；调用方据此决定要不要 `cvtColor`（本机 0.34 ms/帧）。"""
        return bool(self.drop_non_square_color or self.drop_off_palette)

    def validate(self) -> None:
        if int(self.edge_margin_px) < 0:
            raise ValueError(f"postprocess.edge_margin_px 不能为负：{self.edge_margin_px}")
        if not 0.0 < float(self.fragment_area_ratio) < 1.0:
            raise ValueError(
                f"postprocess.fragment_area_ratio 必须在 (0, 1) 之间：{self.fragment_area_ratio}")
        lo, hi = float(self.fragment_aspect_min), float(self.fragment_aspect_max)
        if not (0.0 < lo < 1.0 < hi):
            raise ValueError(
                f"postprocess.fragment_aspect_min/max 必须满足 0 < min < 1 < max：{lo}/{hi}")
        if not 0.0 < float(self.square_area_ratio) < 1.0:
            raise ValueError(
                f"postprocess.square_area_ratio 必须在 (0, 1) 之间：{self.square_area_ratio}")
        if not 0.0 < float(self.square_min_aspect) <= 1.0:
            raise ValueError(
                f"postprocess.square_min_aspect 必须在 (0, 1]：{self.square_min_aspect}")
        if not 0.0 < float(self.square_min_extent) <= 1.0:
            raise ValueError(
                f"postprocess.square_min_extent 必须在 (0, 1]：{self.square_min_extent}")
        if not 0.0 < float(self.palette_min_ratio) <= 1.0:
            # 比例不是百分比：写 50 会在这里被拦下，否则所有框都会被判成"没有颜色"
            raise ValueError(
                f"postprocess.palette_min_ratio 必须在 (0, 1]（比例不是百分比）："
                f"{self.palette_min_ratio}")

    @classmethod
    def from_config(cls, section) -> "PostprocessConfig":
        """从配置层的 `postprocess` 段构造运行时配置（两层字段同名，避免重复定义常量）。"""
        if section is None:
            return cls()
        get = lambda name, default: getattr(section, name, default)  # noqa: E731
        return cls(
            drop_edge_fragments=bool(get("drop_edge_fragments", False)),
            edge_margin_px=int(get("edge_margin_px", DEFAULT_EDGE_MARGIN_PX)),
            fragment_area_ratio=float(get("fragment_area_ratio", DEFAULT_FRAGMENT_AREA_RATIO)),
            fragment_aspect_min=float(get("fragment_aspect_min", DEFAULT_ASPECT_MIN)),
            fragment_aspect_max=float(get("fragment_aspect_max", DEFAULT_ASPECT_MAX)),
            drop_non_square_color=bool(get("drop_non_square_color", False)),
            square_area_ratio=float(get("square_area_ratio", DEFAULT_SQUARE_AREA_RATIO)),
            square_min_aspect=float(get("square_min_aspect", DEFAULT_SQUARE_MIN_ASPECT)),
            square_min_extent=float(get("square_min_extent", DEFAULT_SQUARE_MIN_EXTENT)),
            drop_off_palette=bool(get("drop_off_palette", False)),
            palette_min_ratio=float(get("palette_min_ratio", DEFAULT_PALETTE_MIN_RATIO)),
        )

    def area_ratio(self, det: Detection, image_shape) -> float:
        """框面积占整图的比例；图尺寸异常时返回 0.0（当作"很小"，交给后面的规则）。"""
        h_img, w_img = int(image_shape[0]), int(image_shape[1])
        if h_img <= 0 or w_img <= 0 or det.width <= 0 or det.height <= 0:
            return 0.0
        return (det.width * det.height) / float(w_img * h_img)

    def is_edge_fragment(self, det: Detection, image_shape) -> bool:
        """这个框是不是"贴边 + 小 + 细长"的背景碎片。"""
        h_img, w_img = int(image_shape[0]), int(image_shape[1])
        if h_img <= 0 or w_img <= 0 or det.width <= 0 or det.height <= 0:
            return False
        x1, y1, x2, y2 = det.bbox_xyxy
        m = int(self.edge_margin_px)
        on_edge = x1 <= m or y1 <= m or x2 >= w_img - m or y2 >= h_img - m
        if not on_edge:
            return False
        if self.area_ratio(det, image_shape) >= float(self.fragment_area_ratio):
            return False
        aspect = det.width / float(det.height)
        return aspect < float(self.fragment_aspect_min) or aspect > float(self.fragment_aspect_max)

    def is_small(self, det: Detection, image_shape) -> bool:
        """面积小到需要做"方形"二审的框；近处大目标直接放行。"""
        return self.area_ratio(det, image_shape) < float(self.square_area_ratio)

    def is_non_square(self, stats: ColorShapeStats) -> bool:
        """颜色掩膜像不像一块实心方；哪一条不达标都算不像。"""
        return (float(stats.aspect) < float(self.square_min_aspect)
                or float(stats.extent) < float(self.square_min_extent))

    def is_off_palette(self, stats: ColorShapeStats) -> bool:
        """框内几乎没有阈值表里的颜色（木色门框、橙色/肤色物体）。"""
        return float(stats.palette_ratio) < float(self.palette_min_ratio)


def color_shape_stats(hsv: np.ndarray,
                     bbox,
                     thresholds: dict,
                     color_cfg: ColorConfig | None = None,
                     morph_kernel: int = DEFAULT_MORPH_KERNEL) -> ColorShapeStats | None:
    """算一个框的"颜色形状"统计量。

    步骤：裁框 -> 算有效像素掩膜 -> 把阈值表里所有颜色取并集（"调色板"）并与有效像素
    取交集 -> 闭运算连噪点 -> 取最大连通域量外接矩形与面积占比。

    :param hsv: 整帧的 HSV 图（`cv2.COLOR_BGR2HSV` 的结果，H 范围 0~179）
    :param bbox: 框，(x1, y1, x2, y2) 像素、半开上界
    :param thresholds: `color_check.parse_thresholds` 的结果（颜色名 -> 段元组）
    :param color_cfg: 判色门槛（同 `configs/color_thresholds.yaml` 的 `color:` 段）
    :param morph_kernel: 闭运算核边长
    :return: 统计量；框太小、调色板为空、有效像素不足时返回 None
             —— 调用方应当**放行**这个框（看不清就不下结论，宁可漏杀）

    :raises ValueError: `morph_kernel` 小于 1（否则 `cv2.morphologyEx` 会直接崩）
    """
    if not thresholds or hsv is None:
        return None
    if int(morph_kernel) < 1:
        raise ValueError(f"morph_kernel 至少为 1：{morph_kernel}")
    cfg = color_cfg or ColorConfig()
    height, width = hsv.shape[:2]
    x1, y1, x2, y2 = clip_bbox(bbox, width, height)
    if x2 - x1 < MIN_EVALUABLE_SIDE_PX or y2 - y1 < MIN_EVALUABLE_SIDE_PX:
        return None

    roi = hsv[y1:y2, x1:x2]
    valid = valid_pixel_mask(roi, cfg.min_saturation, cfg.min_value) > 0
    n_valid = int(np.count_nonzero(valid))
    if n_valid < int(cfg.min_valid_pixels):
        return None                      # 太暗/太灰：判不出颜色，也就判不出形状

    mask = np.zeros(roi.shape[:2], dtype=np.uint8)
    for segments in thresholds.values():
        mask = cv2.bitwise_or(mask, mask_for_segments(roi, segments))
    # 命中必须是"有效像素"：与 color_ratios 同口径，否则分子分母不是同一批像素
    mask = cv2.bitwise_and(mask, valid.astype(np.uint8) * 255)
    n_mask = int(np.count_nonzero(mask))
    palette_ratio = n_mask / float(n_valid)

    kernel = np.ones((int(morph_kernel), int(morph_kernel)), dtype=np.uint8)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return ColorShapeStats(0.0, 0.0, palette_ratio, n_valid, n_mask)

    biggest = max(contours, key=cv2.contourArea)
    (_, _), (rect_w, rect_h), _ = cv2.minAreaRect(biggest)
    long_side = max(float(rect_w), float(rect_h))
    aspect = (min(float(rect_w), float(rect_h)) / long_side) if long_side > 0 else 0.0
    box_area = float((x2 - x1) * (y2 - y1))
    extent = cv2.contourArea(biggest) / box_area if box_area > 0 else 0.0
    return ColorShapeStats(aspect, extent, palette_ratio, n_valid, n_mask)


def _image_shape(image) -> tuple:
    """兼容两种入参：BGR 数组（取 `.shape`）或直接给的形状元组。"""
    if isinstance(image, np.ndarray):
        return image.shape
    if image is None:
        raise ValueError("image 不能为 None：形状类规则需要 (H, W) 才能判断贴边与面积")
    return tuple(image)


def filter_detections(detections,
                      image,
                      cfg: PostprocessConfig | None = None,
                      hsv: np.ndarray | None = None,
                      thresholds: dict | None = None,
                      color_cfg: ColorConfig | None = None) -> list:
    """按配置过滤检出物；ArUco 码不受影响（它不是矩形框，几何规则不适用）。

    :param detections: `Detection` / `ArucoMarker` 的混合列表
    :param image: 原图 BGR 数组（推荐）或 `(H, W, ...)` 形状元组；只有形状类规则时
                  传形状就够，开了 `drop_non_square_color` / `drop_off_palette` 必须传 HSV
    :param cfg: 过滤参数；None 表示不过滤
    :param hsv: 整帧 HSV 图；`cfg.needs_pixels` 且存在需按像素检查的框时必填
    :param thresholds: 颜色阈值表；同上必填
    :param color_cfg: 判色门槛；None 用 `ColorConfig()` 默认值
    :return: 过滤后的新列表（保持原顺序）

    :raises ValueError: 开了需要像素的规则、且确有候选框要按像素检查，却没给 `hsv` / `thresholds`
                        （宁可报错，也不要"以为在过滤、其实静默没过滤"；
                        空帧与纯码帧没有要检查的框，不报错）
    """
    if cfg is None:
        return list(detections)
    shape = _image_shape(image)
    # 只有"真会被像素规则检查的框"存在时才要求 HSV：空帧没有可过滤目标，纯码帧的码
    # 在下面直接放行。空场帧很常见，不能因为调用方没传 HSV 就把正常空帧判成错误。
    needs_pixels_now = cfg.needs_pixels and any(
        isinstance(d, Detection) and not is_marker(d) for d in detections)
    if needs_pixels_now and (hsv is None or not thresholds):
        raise ValueError(
            "postprocess 开了需要像素的规则（drop_non_square_color / drop_off_palette），"
            "有候选框需要按像素检查，但没有传 hsv/thresholds："
            "调用方要先 cvtColor(BGR2HSV) 并把阈值表传进来")

    kept = []
    for det in detections:
        if is_marker(det) or not isinstance(det, Detection):
            kept.append(det)                     # 码直接放行
            continue
        if cfg.drop_edge_fragments and cfg.is_edge_fragment(det, shape):
            continue
        if cfg.needs_pixels:
            # 先看"要不要算"，再算：近处大目标免检，而它们恰好是最费时的那几个
            # （掩膜按框面积算，500×500 的框是 60×60 的 70 倍）。实测这样能把
            # 逐帧开销从 2.6 ms 压到 0.09 ms（52 图、平均 3.1 个框/帧，1280×1024）。
            want_shape = cfg.drop_non_square_color and cfg.is_small(det, shape)
            want_palette = cfg.drop_off_palette
            if want_shape or want_palette:
                stats = color_shape_stats(hsv, det.bbox_xyxy, thresholds, color_cfg)
                if stats is not None:                # None = 看不清，放行
                    if want_shape and cfg.is_non_square(stats):
                        continue
                    if want_palette and cfg.is_off_palette(stats):
                        continue
        kept.append(det)
    return kept

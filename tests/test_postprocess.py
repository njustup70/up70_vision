"""检出后过滤的三条规则（贴边碎片 / 方形 / 调色板）的回归测试。

验什么
    ① 贴边碎片：只该丢"贴边 + 面积小 + 细长"三者同时成立的框；任何一条不成立都必须
       保留——尤其贴边的正常方块（README 里 4/7 的漏检都在画面边缘）。
    ② 方形：只该丢"面积小、且框内颜色掩膜不像实心方"的框；面积大的免检，
       看不清（太暗/太灰）的放行，不能因为"没把握"就把真目标扔掉。
    ③ 调色板：分母是"红+蓝+…合计"，**不是单色过半**——后者会把半红半蓝的 top
       全部误杀（R 从 0.94 掉到 0.56，见 configs/default.yaml 的注释）。
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

try:
    from vision.types import Detection
    from vision.yolo.color_check import parse_thresholds
    from vision.yolo.postprocess import PostprocessConfig, filter_detections
    from vision.config.schema import ConfigError, from_dict
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from vision.types import Detection
    from vision.yolo.color_check import parse_thresholds
    from vision.yolo.postprocess import PostprocessConfig, filter_detections
    from vision.config.schema import ConfigError, from_dict

SHAPE = (1024, 1280, 3)          # H, W
CFG_ON = PostprocessConfig(drop_edge_fragments=True)

# 与 configs/color_thresholds.yaml 同一张表（测试不依赖工作目录，自己带一份）
PALETTE = parse_thresholds({
    "red": [[0, 120, 70, 10, 255, 255], [170, 120, 70, 179, 255, 255]],
    "yellow": [[20, 120, 70, 40, 255, 255]],
    "green": [[45, 120, 70, 75, 255, 255]],
    "cyan": [[80, 120, 70, 100, 255, 255]],
    "blue": [[105, 120, 70, 135, 255, 255]],
    "magenta": [[135, 120, 70, 165, 255, 255]],
})


def det(x1, y1, x2, y2, cls=0):
    return Detection(bbox_xyxy=(x1, y1, x2, y2), class_name="block" if cls == 0 else "top",
                     class_id=cls, score=0.9)


def test_drops_edge_sliver():
    """贴边（x1=0）+ 面积小（约 0.1%）+ 细长（宽高比 0.2）→ 丢。"""
    sliver = det(0, 500, 12, 560)
    assert filter_detections([sliver], SHAPE, CFG_ON) == []


def test_keeps_normal_target_at_edge():
    """贴边但形状正常、面积够大 → 必须保留（真块常在边缘）。"""
    normal = det(0, 400, 180, 600)          # 宽高比 0.9，面积约 2.7%
    assert filter_detections([normal], SHAPE, CFG_ON) == [normal]


def test_keeps_sliver_in_middle():
    """细长小框但不在边缘 → 保留（不按形状一刀切）。"""
    middle = det(600, 500, 612, 560)
    assert filter_detections([middle], SHAPE, CFG_ON) == [middle]


def test_keeps_large_sliver_at_edge():
    """贴边且细长、但面积大 → 保留（可能是斜视的大目标）。"""
    big = det(0, 100, 40, 900)              # 宽高比 0.05，但面积约 1.3%… 换成更大
    bigger = det(0, 100, 120, 1000)         # 面积约 8.4%
    out = filter_detections([big, bigger], SHAPE, CFG_ON)
    assert bigger in out


def test_disabled_keeps_everything():
    sliver = det(0, 500, 12, 560)
    assert filter_detections([sliver], SHAPE, PostprocessConfig(drop_edge_fragments=False)) == [sliver]


def test_none_config_keeps_everything():
    sliver = det(0, 500, 12, 560)
    assert filter_detections([sliver], SHAPE, None) == [sliver]


def test_aruco_marker_is_never_filtered():
    class FakeMarker:
        marker_id = 3
        corners_px = None
        center_px = (0.0, 0.0)

    marker = FakeMarker()
    assert filter_detections([marker], SHAPE, CFG_ON) == [marker]


def test_from_config_reads_section():
    cfg = from_dict({"postprocess": {"drop_edge_fragments": True, "fragment_area_ratio": 0.05}})
    runtime = PostprocessConfig.from_config(cfg.postprocess)
    assert runtime.drop_edge_fragments is True
    assert runtime.fragment_area_ratio == 0.05


def test_config_defaults_are_off():
    cfg = from_dict({})
    assert cfg.postprocess.drop_edge_fragments is False


def test_config_rejects_bad_values():
    with pytest.raises(ConfigError):
        from_dict({"postprocess": {"fragment_area_ratio": 1.5}})
    with pytest.raises(ConfigError):
        from_dict({"postprocess": {"fragment_aspect_min": 1.2}})


# ============================================================ 像素类规则（方形 / 调色板）
#
# 用合成图而不是真图：真图进版本库太重，而这三条规则只依赖"框里有什么颜色"，
# 画出来的方块/细条/橙块能把每种边界都覆盖到。

RED_BGR = (0, 0, 255)
BLUE_BGR = (255, 0, 0)
CANVAS_H, CANVAS_W = 480, 640


def canvas() -> np.ndarray:
    """深灰底：S=0，判色时不算有效像素，所以有效像素全部来自画上去的色块。"""
    return np.full((CANVAS_H, CANVAS_W, 3), (40, 40, 40), dtype=np.uint8)


def fill(img, x1, y1, x2, y2, bgr) -> np.ndarray:
    """把一块矩形涂成指定颜色（半开上界，与 bbox 同一约定）。"""
    img[y1:y2, x1:x2] = bgr
    return img


def _pixels(img):
    """过滤函数要的两样像素输入：HSV 图 + 阈值表（模拟 pipeline 里的调用）。"""
    return dict(hsv=cv2.cvtColor(img, cv2.COLOR_BGR2HSV), thresholds=PALETTE)


def hsv_of(h, s=255, v=255):
    """按 OpenCV 的 HSV（H 0~179）造一个 BGR 颜色。"""
    hsv = np.array([[[h, s, v]]], dtype=np.uint8)
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


CFG_SQUARE = PostprocessConfig(drop_non_square_color=True)
CFG_PALETTE = PostprocessConfig(drop_off_palette=True)


def test_square_gate_keeps_solid_block():
    """面积小，但框里是一块实心方 → 保留。"""
    img = fill(canvas(), 20, 20, 90, 90, RED_BGR)
    det_ = det(20, 20, 90, 90)
    assert filter_detections([det_], img, CFG_SQUARE, **_pixels(img)) == [det_]


def test_square_gate_drops_thin_colored_bar():
    """面积小 + 细长色条（宽高比 0.15）→ 丢。"""
    img = fill(canvas(), 20, 20, 32, 100, RED_BGR)
    assert filter_detections([det(20, 20, 32, 100)], img, CFG_SQUARE, **_pixels(img)) == []


def test_square_gate_keeps_large_box_without_second_check():
    """面积 ≥ 2% 免检：斜视/截断的大目标不因为"形状不像方"被误杀。"""
    img = fill(canvas(), 200, 200, 212, 320, RED_BGR)      # 里面只有一根细条
    big = det(100, 100, 220, 220)                          # 但框本身 4.7%
    assert filter_detections([big], img, CFG_SQUARE, **_pixels(img)) == [big]


def test_square_gate_keeps_dark_box():
    """太暗（V 低于下限）判不出颜色 → 统计为 None → 放行，不拿"看不清"当"不是目标"。"""
    img = fill(canvas(), 20, 20, 90, 90, (0, 0, 30))
    box = det(20, 20, 90, 90)
    assert filter_detections([box], img, CFG_SQUARE, **_pixels(img)) == [box]


def test_square_gate_disabled_keeps_bar():
    """规则关掉时什么都不丢。"""
    img = fill(canvas(), 20, 20, 32, 100, RED_BGR)
    bar = det(20, 20, 32, 100)
    assert filter_detections([bar], img, PostprocessConfig(), **_pixels(img)) == [bar]


def test_palette_gate_drops_off_palette_object():
    """木色/橙色（H≈15，落在红与黄之间的空档）不算目标色 → 丢。"""
    img = fill(canvas(), 20, 20, 90, 90, hsv_of(15))
    assert filter_detections([det(20, 20, 90, 90)], img, CFG_PALETTE, **_pixels(img)) == []


def test_palette_gate_keeps_half_red_half_blue_top():
    """半红半蓝的 top：单色各占约 0.46，合计约 0.93 → 必须保留。

    这是"整框必须判出单一颜色"那个旧写法的回归测试：那样写会把 top 全部误杀。
    """
    img = canvas()
    fill(img, 20, 20, 90, 52, RED_BGR)          # 上 32 行红
    fill(img, 20, 52, 90, 90, BLUE_BGR)         # 下 38 行蓝
    top = det(20, 20, 90, 90, cls=1)
    assert filter_detections([top], img, CFG_PALETTE, **_pixels(img)) == [top]


def test_pixel_rules_require_hsv():
    """开了需要像素的规则却没传 hsv/thresholds → 必须报错，不能静默不过滤。"""
    img = fill(canvas(), 20, 20, 90, 90, RED_BGR)
    with pytest.raises(ValueError):
        filter_detections([det(20, 20, 90, 90)], img, CFG_SQUARE, thresholds={"red": ()})
    with pytest.raises(ValueError):
        filter_detections([det(20, 20, 90, 90)], img, CFG_SQUARE,
                          hsv=cv2.cvtColor(img, cv2.COLOR_BGR2HSV))


def test_empty_frame_with_pixel_rules_does_not_raise():
    """空帧没有可过滤的框：不传 hsv/thresholds 也不该报错（空场帧很常见）。"""
    assert filter_detections([], SHAPE, CFG_SQUARE) == []
    assert filter_detections([], SHAPE, CFG_PALETTE) == []


def test_marker_only_frame_with_pixel_rules_does_not_raise():
    """纯码帧的码直接放行，不需要 HSV。"""
    class FakeMarker:
        marker_id = 7
        corners_px = None
        center_px = (0.0, 0.0)

    marker = FakeMarker()
    assert filter_detections([marker], SHAPE, CFG_SQUARE) == [marker]


def test_process_frame_empty_detections_with_pixel_rules():
    """回归：零检出 + 像素规则曾抛 ValueError，把正常空场帧判成故障。

    必须走 process_frame——bug 只在“检测器返回空列表、pipeline 因而不算 HSV”
    这条真实路径上出现，直接调 filter_detections 复现不到。
    """
    from vision.types import Frame
    from vision.yolo.pipeline import process_frame

    class EmptyDetector:
        def detect(self, image_bgr):
            return []

    frame = Frame(np.zeros((64, 64, 3), np.uint8), index=0, source="test")
    assert process_frame(frame, EmptyDetector(), PALETTE,
                         post_cfg=CFG_SQUARE).detections == []


def test_needs_pixels_property():
    """只有像素类规则才需要 HSV；纯几何规则不需要（省一次 cvtColor）。"""
    assert PostprocessConfig(drop_edge_fragments=True).needs_pixels is False
    assert PostprocessConfig(drop_non_square_color=True).needs_pixels is True
    assert PostprocessConfig(drop_off_palette=True).needs_pixels is True


def test_from_config_reads_pixel_rule_fields():
    cfg = from_dict({"postprocess": {"drop_non_square_color": True,
                                     "square_min_aspect": 0.7,
                                     "palette_min_ratio": 0.6}})
    runtime = PostprocessConfig.from_config(cfg.postprocess)
    assert runtime.drop_non_square_color is True
    assert runtime.square_min_aspect == 0.7
    assert runtime.palette_min_ratio == 0.6
    assert runtime.drop_off_palette is False          # 没写就是关


def test_pixel_rule_defaults_are_off():
    cfg = from_dict({})
    assert cfg.postprocess.drop_non_square_color is False
    assert cfg.postprocess.drop_off_palette is False


def test_config_rejects_bad_pixel_rule_values():
    with pytest.raises(ConfigError):
        from_dict({"postprocess": {"square_min_aspect": 1.5}})
    with pytest.raises(ConfigError):
        from_dict({"postprocess": {"palette_min_ratio": 50}})     # 百分比当比例写
    with pytest.raises(ConfigError):
        from_dict({"postprocess": {"square_area_ratio": 0.0}})

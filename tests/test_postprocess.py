"""检出后过滤（贴边碎片）的回归测试。

验什么
    这条规则只该丢"贴边 + 面积小 + 细长"三者同时成立的框；
    任何一条不成立都必须保留——尤其贴边的正常方块（README 里 4/7 的漏检都在画面边缘）。
"""

import sys
from pathlib import Path

import pytest

try:
    from vision.types import Detection
    from vision.yolo.postprocess import PostprocessConfig, filter_detections
    from vision.config.schema import ConfigError, from_dict
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from vision.types import Detection
    from vision.yolo.postprocess import PostprocessConfig, filter_detections
    from vision.config.schema import ConfigError, from_dict

SHAPE = (1024, 1280, 3)          # H, W
CFG_ON = PostprocessConfig(drop_edge_fragments=True)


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

"""检出后的过滤规则：把"形状不像目标"的框丢掉，压误检。

为什么需要
    比赛场地的背景和训练集不一样，模型会把货架边、桌沿、门框这类**细长碎片**认成方块。
    补新场地的照片解决不了（拍不完），所以先在推理后加一道纯几何的闸门：
    只丢"同时满足三个条件"的框——贴着画面边缘、面积很小、而且细长。

为什么是这三个条件一起
    单独用任何一条都会误杀真目标：
        · 只看"贴边"——块常常就在画面边缘，README 里 4/7 的漏检都在边缘；
        · 只看"细长"——方块斜视时会变扁，宽高比能到 0.5 附近；
        · 只看"面积小"——远处的真目标本来就小。
    三条同时成立时，才基本只剩背景碎片。

实测（v4，test 52 图/165 框，conf 0.45）：
    不过滤   TP 150  FP 9  FN 15   P 0.943  R 0.909  F1 0.926
    开本规则 TP 148  FP 5  FN 17   P 0.967  R 0.897  F1 0.931
    也就是 FP 砍掉 44%，代价是召回 -1.2pp，F1 反而略升。

怎么关
    `configs/default.yaml` 的 `postprocess.drop_edge_fragments: false`，
    或者命令行 `--set postprocess.drop_edge_fragments=false`。

谁在用
    `yolo/pipeline.process_frame`（CLI/API/HTTP 服务共用）、`cli/live.py`（实时窗口）。
"""

from __future__ import annotations

from dataclasses import dataclass

from ..types import Detection, is_marker

#: 判定"贴边"时允许的像素余量（框边落在这几像素内就算贴边）
DEFAULT_EDGE_MARGIN_PX = 2
#: 碎片面积占整图比例的上限（0.02 = 2%）
DEFAULT_FRAGMENT_AREA_RATIO = 0.02
#: 正常目标的宽高比区间；超出这个区间算"细长"
DEFAULT_ASPECT_MIN = 0.5
DEFAULT_ASPECT_MAX = 1.8


@dataclass
class PostprocessConfig:
    """检出后过滤参数（来自 configs/default.yaml 的 `postprocess` 段）。"""

    drop_edge_fragments: bool = False
    edge_margin_px: int = DEFAULT_EDGE_MARGIN_PX
    fragment_area_ratio: float = DEFAULT_FRAGMENT_AREA_RATIO
    fragment_aspect_min: float = DEFAULT_ASPECT_MIN
    fragment_aspect_max: float = DEFAULT_ASPECT_MAX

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
        )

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
        area_ratio = (det.width * det.height) / float(w_img * h_img)
        if area_ratio >= float(self.fragment_area_ratio):
            return False
        aspect = det.width / float(det.height)
        return aspect < float(self.fragment_aspect_min) or aspect > float(self.fragment_aspect_max)


def filter_detections(detections, image_shape, cfg: PostprocessConfig | None = None) -> list:
    """按配置过滤检出物；ArUco 码不受影响（它不是矩形框，几何规则不适用）。

    :param detections: `Detection` / `ArucoMarker` 的混合列表
    :param image_shape: 原图 `(H, W, ...)`；用来算面积比与判断贴边
    :param cfg: 过滤参数；None 表示不过滤
    :return: 过滤后的新列表（保持原顺序）
    """
    if cfg is None or not cfg.drop_edge_fragments:
        return list(detections)
    kept = []
    for det in detections:
        if is_marker(det) or not isinstance(det, Detection):
            kept.append(det)                     # 码直接放行
            continue
        if cfg.is_edge_fragment(det, image_shape):
            continue
        kept.append(det)
    return kept

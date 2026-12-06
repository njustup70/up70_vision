"""评测"检出后过滤"各条规则在某个数据集划分上的收益，给调参一个统一口径。

用大白话说
    改 `postprocess` 的开关很容易"感觉变好了"：图上少几个框，看着就干净。
    这个脚本把话说死——同一批 detections，只改过滤规则，逐个组合算 TP/FP/FN。
    规则再好，也不能凭空多出框：**TP+FN 的总真值数不变，能变的只有 FP 与漏掉的真目标**。

口径（与 `lab/eval_errors.py` 不同，这里是过滤评测，不是模型评测）
    · 匹配：IoU ≥ 0.5，类别不参与判定（`block`/`top` 判反是模型的错，不是过滤的错）；
    · TP = 保留下来的框里能对上真值的；FP = 保留下来的框里对不上的；
    · 重复框（同一个真值被两个框命中）第二次出现算 FP；
    · FN = 真值里没被任何保留框命中的。
    所以"不过滤"那一行的 TP+FP 就是模型原始输出数，可以拿来对数。

用法（仓库根执行）
    PYTHONPATH=. ~/.venvs/vision/bin/python lab/eval_postprocess.py \
        --data data/yolo_real_v5 --split test \
        --model knowledge/models/yolov8n_v9clean.onnx --conf 0.45

    只看某几条规则：
    ... --only default,shape
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vision.config.loader import (  # noqa: E402
    load_config, load_thresholds, resolve_thresholds_path)
from vision.yolo.color_check import ColorConfig  # noqa: E402
from vision.yolo.detector import YoloDetector  # noqa: E402
from vision.yolo.postprocess import PostprocessConfig, filter_detections  # noqa: E402

IOU_MATCH = 0.5


def load_gt(img_path: str, data_root: str) -> list:
    """按 ultralytics 布局读标签：`images/<split>/x.jpg` → `labels/<split>/x.txt`。"""
    rel = os.path.relpath(img_path, os.path.join(data_root, "images"))
    lab = os.path.join(data_root, "labels", os.path.splitext(rel)[0] + ".txt")
    if not os.path.exists(lab):
        return []
    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    out = []
    for line in open(lab, encoding="utf-8"):
        parts = line.split()
        if len(parts) != 5:
            continue
        cls, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
        out.append((cls, (cx - bw / 2) * w, (cy - bh / 2) * h,
                    (cx + bw / 2) * w, (cy + bh / 2) * h))
    return out


def iou(a, b) -> float:
    """两个框的交并比（半开上界，与 `vision.types.iou` 同口径）。"""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def evaluate(cases, cfg: PostprocessConfig, thresholds, color_cfg) -> dict:
    """跑一种过滤配置，返回 TP/FP/FN/P/R/F1。

    :param cases: `[(hsv, gts, detections), ...]`，检测只跑一次，各配置共用
    :param cfg: 过滤参数；`None` 表示不过滤
    :param thresholds: 颜色阈值表
    :param color_cfg: 判色门槛
    """
    tp = fp = fn = 0
    for hsv, gts, dets in cases:
        used = [False] * len(gts)
        kept = filter_detections(dets, hsv.shape, cfg, hsv=hsv,
                                 thresholds=thresholds, color_cfg=color_cfg)
        for det in kept:
            hits = [(i, iou(det.bbox_xyxy, g[1:])) for i, g in enumerate(gts)
                    if iou(det.bbox_xyxy, g[1:]) >= IOU_MATCH]
            if not hits:
                fp += 1
                continue
            best = max(hits, key=lambda t: t[1])[0]
            if used[best]:
                fp += 1                      # 重复框：同一真值被第二个框再命中一次
                continue
            used[best] = True
            tp += 1
        fn += sum(1 for flag in used if not flag)
    precision = tp / float(tp + fp) if tp + fp else 0.0
    recall = tp / float(tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(tp=tp, fp=fp, fn=fn, P=precision, R=recall, F1=f1)


CASES = {
    # 名字: (说明, PostprocessConfig)
    "off": ("三条全关", PostprocessConfig()),
    "edge": ("只开贴边碎片", PostprocessConfig(drop_edge_fragments=True)),
    "shape": ("只开方形检查", PostprocessConfig(drop_non_square_color=True)),
    "palette": ("只开调色板检查", PostprocessConfig(drop_off_palette=True)),
    "edge+shape": ("贴边碎片 + 方形", PostprocessConfig(
        drop_edge_fragments=True, drop_non_square_color=True)),
    "all": ("三条全开", PostprocessConfig(
        drop_edge_fragments=True, drop_non_square_color=True, drop_off_palette=True)),
}


def main() -> int:
    ap = argparse.ArgumentParser(description="检出后过滤的收益评测")
    ap.add_argument("--data", default="data/yolo_real_v5")
    ap.add_argument("--split", default="test")
    ap.add_argument("--model", default="knowledge/models/yolov8n_v9clean.onnx")
    ap.add_argument("--conf", type=float, default=0.45)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--only", default="", help="只跑这些名字，逗号分隔（默认全部）")
    args = ap.parse_args()

    cfg, config_path = load_config(args.config)
    thresholds = load_thresholds(resolve_thresholds_path(cfg, config_path))
    color_cfg = ColorConfig(min_saturation=cfg.color.min_saturation,
                            min_value=cfg.color.min_value,
                            hit_ratio_min=cfg.color.hit_ratio_min,
                            ignore_border_px=cfg.color.ignore_border_px,
                            min_valid_pixels=cfg.color.min_valid_pixels)

    detector = YoloDetector(weights=args.model, conf=args.conf)
    paths = sorted(glob.glob(os.path.join(args.data, "images", args.split, "*.jpg")))
    cases = []
    for path in paths:
        img = cv2.imread(path)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        cases.append((hsv, load_gt(path, args.data), detector.detect(img)))

    wanted = [name.strip() for name in args.only.split(",") if name.strip()] or list(CASES)
    base = None
    print(f"\n{args.model} @ conf {args.conf} / {args.data} {args.split}"
          f"（{len(cases)} 图）")
    print(f"{'配置':14s} {'说明':18s} {'TP':>4s} {'FP':>4s} {'FN':>4s}"
          f" {'P':>6s} {'R':>6s} {'F1':>6s} {'ΔF1':>7s}")
    for name in wanted:
        if name not in CASES:
            print(f"未知配置 {name!r}，可选：{', '.join(CASES)}", file=sys.stderr)
            return 2
        note, post = CASES[name]
        stat = evaluate(cases, post, thresholds, color_cfg)
        if base is None:
            base = stat
        print(f"{name:14s} {note:18s} {stat['tp']:4d} {stat['fp']:4d} {stat['fn']:4d}"
              f" {stat['P']:6.3f} {stat['R']:6.3f} {stat['F1']:6.3f}"
              f" {stat['F1'] - base['F1']:+7.3f}")

    # 最后一行永远是最新读数：配置文件的默认值，别只看上面几行就下结论
    default_post = PostprocessConfig.from_config(cfg.postprocess)
    stat = evaluate(cases, default_post, thresholds, color_cfg)
    flags = [n for n, v in (("贴边", default_post.drop_edge_fragments),
                            ("方形", default_post.drop_non_square_color),
                            ("调色板", default_post.drop_off_palette)) if v]
    print(f"{'配置文件':14s} {'开：' + ('/'.join(flags) or '无'):18s}"
          f" {stat['tp']:4d} {stat['fp']:4d} {stat['fn']:4d}"
          f" {stat['P']:6.3f} {stat['R']:6.3f} {stat['F1']:6.3f}"
          f" {stat['F1'] - base['F1']:+7.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

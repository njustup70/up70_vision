#!/usr/bin/env python3
"""将按 S 保存的快照四件套（pair.npz + result.json）一键转换为已验收的 arm_vision YAML 配置。

常用示例（在仓库根目录执行）：
  # 1) 自动查找 output/arm_vision 下最新一次快照，标定并直接同步到 configs/arm_vision.yaml
  /usr/bin/python3 scripts/sync_ground_yaml.py --latest

  # 2) 指定快照目录（或单独的 pair.npz），同步到 configs/arm_vision.yaml
  /usr/bin/python3 scripts/sync_ground_yaml.py output/arm_vision/run_xxx/snapshots/20261208_xxx

  # 3) 仅验算打印结果，不修改任何文件
  /usr/bin/python3 scripts/sync_ground_yaml.py --latest --dry-run

  # 4) 桌面测试且桌外地板露出面积过大时，可显式限制桌面最大深度（米）
  /usr/bin/python3 scripts/sync_ground_yaml.py --latest --max-ground-z 1.1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / 'vision_lib', REPO_ROOT / 'vision_lib/vision_depth'):
    extra_s = str(extra)
    if extra_s not in sys.path:
        sys.path.insert(0, extra_s)

from vision_depth.arm_pipeline import load_arm_config  # noqa: E402
from vision_depth.ground_calibrate import (  # noqa: E402
    calibrate_ground_from_frame,
    infer_intrinsics_from_snapshot,
    update_arm_vision_yaml,
)


def _find_latest_snapshot(output_root: Path) -> Path:
    candidates = [
        p.parent
        for p in output_root.rglob('pair.npz')
        if p.is_file()
    ]
    if not candidates:
        raise FileNotFoundError(f'在 {output_root} 下未找到任何包含 pair.npz 的快照目录')
    return max(candidates, key=lambda d: (d / 'pair.npz').stat().st_mtime)


def _resolve_snapshot_inputs(target: Path, json_override: Path | None) -> tuple[Path, Path | None]:
    if target.is_dir():
        npz_path = target / 'pair.npz'
        if not npz_path.is_file():
            npzs = sorted(target.glob('*.npz'))
            if not npzs:
                raise FileNotFoundError(f'{target} 下未找到 pair.npz')
            npz_path = npzs[0]
        json_path = json_override if json_override is not None else (target / 'result.json')
        if not json_path.is_file():
            json_path = None
        return npz_path, json_path

    if target.is_file() and target.suffix == '.npz':
        json_path = json_override if json_override is not None else (target.parent / 'result.json')
        if not json_path.is_file():
            json_path = None
        return target, json_path

    raise FileNotFoundError(f'无效快照路径（需要快照目录或 .npz 文件）：{target}')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='从快照（pair.npz + result.json）一键拟合桌面/地面平面、交叉验收并同步 YAML 配置。'
    )
    parser.add_argument(
        'snapshot',
        nargs='?',
        help='快照目录（含 pair.npz 与 result.json）或直接传入 .npz 路径；与 --latest 二选一',
    )
    parser.add_argument(
        '--latest',
        action='store_true',
        help='自动选取 output/arm_vision 下最新保存的快照目录',
    )
    parser.add_argument(
        '--result-json',
        type=Path,
        default=None,
        help='可选：显式指定 result.json 路径（当 pair.npz 与 result.json 不在同一目录时使用）',
    )
    parser.add_argument(
        '--base-yaml',
        type=Path,
        default=REPO_ROOT / 'configs/arm_vision.yaml',
        help='基础模板 YAML（默认 configs/arm_vision.yaml）',
    )
    parser.add_argument(
        '-o', '--output',
        type=Path,
        default=REPO_ROOT / 'configs/arm_vision.yaml',
        help='写入目标 YAML（默认直接更新 configs/arm_vision.yaml；presets/initial_pose 永不覆写）',
    )
    parser.add_argument(
        '--max-ground-z',
        type=float,
        default=None,
        help='可选：限制桌面/地面背景最大深度（米），例如桌外地板干扰严重时传 1.1',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='仅拟合与交叉验收并打印结果，不写入 YAML 文件',
    )
    args = parser.parse_args(argv)

    if args.latest:
        snap_target = _find_latest_snapshot(REPO_ROOT / 'output/arm_vision')
    elif args.snapshot:
        snap_target = Path(args.snapshot).expanduser().resolve()
    else:
        parser.error('请指定快照目录，或传入 --latest 自动使用最新快照')

    npz_path, json_path = _resolve_snapshot_inputs(snap_target, args.result_json)
    print(f'[1/3] 读取快照: npz={npz_path}')
    if json_path is not None:
        print(f'      结果日志: json={json_path}')
        result_json = json.loads(json_path.read_text(encoding='utf-8'))
    else:
        print('      结果日志: 未提供 result.json（按空桌面模式拟合）')
        result_json = None

    data = np.load(npz_path, allow_pickle=True)
    if 'depth' not in data:
        print('ERROR: npz 中缺少 depth 字段', file=sys.stderr)
        return 2
    depth = np.asarray(data['depth'], dtype=np.uint16)

    _, base_params, _, _, _ = load_arm_config(args.base_yaml)
    intr, intr_src = infer_intrinsics_from_snapshot(result_json, depth.shape)
    print(
        f'      相机内参: fx={intr.fx:.2f}, fy={intr.fy:.2f}, '
        f'cx={intr.cx:.2f}, cy={intr.cy:.2f} ({intr_src})'
    )

    objects = (result_json or {}).get('objects') or []
    max_z_mm = None if args.max_ground_z is None else float(args.max_ground_z) * 1000.0
    calib = calibrate_ground_from_frame(
        depth,
        intr,
        objects=objects,
        base_params=base_params,
        max_ground_z_mm=max_z_mm,
    )

    print('\n[2/3] 桌面/地面平面拟合与交叉验收结果:')
    if not calib.get('ok'):
        print(f'  FAIL: {calib.get("reason")}')
        return 1

    print(f'  策略命中         : {calib["candidate_tag"]} (source={calib["source"]})')
    print(f'  RANSAC 内点率    : {calib["inlier_ratio"] * 100:.1f}%')
    print(f'  相机垂直离桌面高 : {calib["d_mm"]:.2f} mm ({calib["d_mm"] / 1000.0:.4f} m)')
    print(f'  相机相对桌面倾角 : {calib["camera_tilt_deg"]:.2f} deg')
    print(f'  nominal_ground_z_m    : {calib["nominal_ground_z_m"]:.4f}')
    print(f'  nominal_ground_normal : {calib["nominal_ground_normal"]}')
    print(f'  ground_band_mm        : {calib["ground_band_mm"]:.1f}')

    if calib.get('verified_objects'):
        print('  目标离线复跑验收 :')
        for obj in calib['verified_objects']:
            if obj['status'] == 'ok':
                ext = obj['extent_mm']
                print(
                    f'    - obj[{obj["index"]}] OK | '
                    f'H_GND={obj["h_gnd_mm"]:.1f} mm | '
                    f'tilt={obj["tilt_deg"]:.2f} deg | '
                    f'rms={obj["edge_rms_mm"]:.2f} mm | '
                    f'fill={obj["fill_ratio"]:.2f} | '
                    f'extent={ext[0]:.1f}x{ext[1]:.1f} mm'
                )
            else:
                print(f'    - obj[{obj["index"]}] {obj["status"]} ({obj["reason"]})')

    if args.dry_run:
        print('\n[3/3] --dry-run 模式：未写入任何 YAML 文件。')
        return 0

    out_path = update_arm_vision_yaml(
        args.base_yaml,
        calib,
        output_yaml=args.output,
        validator=load_arm_config,
    )
    rel_out = out_path.relative_to(REPO_ROOT) if out_path.is_relative_to(REPO_ROOT) else out_path
    print(f'\n[3/3] 已校验并同步写入: {out_path}')
    print('      直接运行验证命令:')
    print(
        f'      ros2 launch vision_depth rgbd_arm.launch.py '
        f'arm_config_file:={rel_out} start_continuous:=true'
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

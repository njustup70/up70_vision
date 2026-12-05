"""d435i_capture.launch.py：启动 Intel RealSense D435i 对齐彩深双流，兼容 Humble 驱动参数名差异。"""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
import yaml

from vision_depth.launch_transport import transport_actions


def _resolve_rs_launch_args(cfg: dict, rs_text: str) -> dict[str, str]:
    """根据已安装的 realsense2_camera rs_launch.py 文本自动匹配参数键名。"""
    color_key = 'rgb_camera.color_profile' if 'rgb_camera.color_profile' in rs_text else 'rgb_camera.profile'
    depth_key = 'depth_module.depth_profile' if 'depth_module.depth_profile' in rs_text else 'depth_module.profile'
    pc_key = 'pointcloud.enable' if 'pointcloud.enable' in rs_text else 'enable_pointcloud'

    args = {
        'camera_name': str(cfg.get('camera_name', 'camera')),
        'enable_color': 'true' if cfg.get('enable_color', True) else 'false',
        'enable_depth': 'true' if cfg.get('enable_depth', True) else 'false',
        'align_depth.enable': 'true' if cfg.get('align_depth', True) else 'false',
        'enable_sync': 'true' if cfg.get('enable_sync', True) else 'false',
        color_key: str(cfg.get('color_profile', '848x480x30')),
        depth_key: str(cfg.get('depth_profile', '848x480x30')),
        'depth_module.emitter_enabled': str(int(cfg.get('emitter_enabled', 1))),
        pc_key: 'true' if cfg.get('enable_pointcloud', False) else 'false',
        'decimation_filter.enable': 'true' if cfg.get('enable_decimation_filter', False) else 'false',
        'spatial_filter.enable': 'true' if cfg.get('enable_spatial_filter', False) else 'false',
        'temporal_filter.enable': 'true' if cfg.get('enable_temporal_filter', False) else 'false',
        'hole_filling_filter.enable': 'true' if cfg.get('enable_hole_filling_filter', False) else 'false',
    }
    if 'camera_namespace' in rs_text:
        args['camera_namespace'] = str(cfg.get('camera_namespace', '/'))
    serial = str(cfg.get('serial_no', '')).strip()
    if serial:
        args['serial_no'] = serial
    return args


def _resolve(context):
    share = Path(get_package_share_directory('vision_depth'))
    cfg_path = LaunchConfiguration('config_file').perform(context).strip()
    if not cfg_path:
        cfg_path = str(share / 'config' / 'd435i_capture.yaml')
    if not os.path.isfile(cfg_path):
        raise RuntimeError(f'D435i 配置文件不存在：{cfg_path}')

    with open(cfg_path, encoding='utf-8') as fh:
        cfg = yaml.safe_load(fh) or {}

    rs_launch = Path(get_package_share_directory('realsense2_camera')) / 'launch' / 'rs_launch.py'
    rs_text = rs_launch.read_text(encoding='utf-8') if rs_launch.is_file() else ''

    serial_override = LaunchConfiguration('serial_no').perform(context).strip()
    if serial_override:
        cfg['serial_no'] = serial_override
    color_override = LaunchConfiguration('color_profile').perform(context).strip()
    if color_override:
        cfg['color_profile'] = color_override
    depth_override = LaunchConfiguration('depth_profile').perform(context).strip()
    if depth_override:
        cfg['depth_profile'] = depth_override

    resolved = _resolve_rs_launch_args(cfg, rs_text)
    transport = LaunchConfiguration('transport').perform(context)
    env_actions = transport_actions(transport, share / 'config' / 'fastdds_shm_only.xml')

    return [
        LogInfo(msg=f'D435i capture: config={cfg_path} transport={transport} args={resolved}'),
        *env_actions,
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(rs_launch)),
            launch_arguments=resolved.items(),
        ),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('transport', default_value='inherit',
                              choices=('inherit', 'zenoh', 'fastdds_shm')),
        DeclareLaunchArgument('config_file', default_value=''),
        DeclareLaunchArgument('serial_no', default_value=''),
        DeclareLaunchArgument('color_profile', default_value=''),
        DeclareLaunchArgument('depth_profile', default_value=''),
        OpaqueFunction(function=_resolve),
    ])

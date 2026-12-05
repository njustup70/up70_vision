"""一键启动 Orbbec Gemini 336L 相机与俯视机械臂视觉节点；本地单机联调默认使用 transport:=inherit。"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    GroupAction,
    IncludeLaunchDescription,
    OpaqueFunction,
    SetEnvironmentVariable,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from vision_depth.launch_transport import TRANSPORT_CHOICES, transport_actions


def _transport(context):
    share = Path(get_package_share_directory('vision_depth'))
    return transport_actions(
        LaunchConfiguration('transport').perform(context),
        share / 'config/fastdds_shm_only.xml',
    )


def _arm_node(context):
    overrides = {}
    for key in ('weights', 'arm_config_file'):
        val = LaunchConfiguration(key).perform(context).strip()
        if val:
            overrides[key] = val
    for key in ('headless', 'start_continuous'):
        val = LaunchConfiguration(key).perform(context).strip().lower()
        if val:
            if val not in ('true', 'false'):
                raise ValueError(f'{key} must be true or false')
            overrides[key] = (val == 'true')
    burst = LaunchConfiguration('burst_frames').perform(context).strip()
    if burst:
        overrides['burst_frames'] = int(burst)
    duration = LaunchConfiguration('max_runtime_s').perform(context).strip()
    if duration:
        overrides['max_runtime_s'] = float(duration)
    return [Node(
        package='vision_depth',
        executable='rgbd_arm_node',
        output='screen',
        parameters=[LaunchConfiguration('config_file').perform(context), overrides],
    )]


def generate_launch_description():
    share = Path(get_package_share_directory('vision_depth'))
    return LaunchDescription([
        DeclareLaunchArgument('start_camera', default_value='true'),
        DeclareLaunchArgument('transport', default_value='inherit', choices=TRANSPORT_CHOICES),
        DeclareLaunchArgument('config_file', default_value=str(share / 'config/rgbd_arm.yaml')),
        DeclareLaunchArgument('camera_config', default_value=str(share / 'config/rgbd_capture.yaml')),
        DeclareLaunchArgument('weights', default_value=''),
        DeclareLaunchArgument('arm_config_file', default_value=''),
        DeclareLaunchArgument('headless', default_value=''),
        DeclareLaunchArgument('start_continuous', default_value=''),
        DeclareLaunchArgument('burst_frames', default_value=''),
        DeclareLaunchArgument('max_runtime_s', default_value=''),
        DeclareLaunchArgument('rviz', default_value='false'),
        OpaqueFunction(function=_transport),
        SetEnvironmentVariable('OPENBLAS_NUM_THREADS', '1'),
        GroupAction(
            actions=[IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(share / 'launch/rgbd_capture.launch.py')),
                launch_arguments={
                    'mode': 'aligned',
                    'config_file': LaunchConfiguration('camera_config'),
                    'transport': LaunchConfiguration('transport'),
                }.items(),
            )],
            scoped=True,
            condition=IfCondition(LaunchConfiguration('start_camera')),
        ),
        OpaqueFunction(function=_arm_node),
        Node(
            package='rviz2',
            executable='rviz2',
            name='rgbd_arm_rviz',
            arguments=['-d', str(share / 'config/rgbd_arm.rviz')],
            condition=IfCondition(LaunchConfiguration('rviz')),
            output='screen',
        ),
    ])

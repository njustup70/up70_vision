"""校验相机和查看器 launch 默认 Zenoh、inherit 继承及 fastdds_shm 兜底逻辑。"""
import importlib.util
from pathlib import Path
import sys

import pytest

pytest.importorskip('launch.actions')
from launch import LaunchContext, LaunchService
from launch.actions import OpaqueFunction, SetLaunchConfiguration
from launch.substitutions import LaunchConfiguration

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'ros2_ws/src/vision_depth'))
from vision_depth.launch_transport import (
    DEFAULT_ARM_DOMAIN_ID,
    DEFAULT_TRANSPORT,
    domain_actions,
    transport_actions,
)


def load_launch(name):
    """读取实际 launch，使用假 driver action 避免启动设备。"""
    spec = importlib.util.spec_from_file_location(name, ROOT/f'ros2_ws/src/vision_depth/launch/{name}.launch.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('rmw', ['rmw_zenoh_cpp', 'rmw_fastrtps_cpp'])
def test_inherit_does_not_modify_parent_environment(rmw):
    """继承模式完全保留 domain、RMW 和已有 profile。"""
    context = LaunchContext()
    context.environment.update(RMW_IMPLEMENTATION=rmw, ROS_DOMAIN_ID='73',
                               FASTRTPS_DEFAULT_PROFILES_FILE='/parent/profile.xml')
    before = dict(context.environment)
    for action in transport_actions('inherit', '/new/profile.xml'):
        action.execute(context)
    assert dict(context.environment) == before


def test_default_is_zenoh_and_fastdds_fallback_sets_profile():
    """默认 Zenoh 仅设 rmw_zenoh_cpp；fastdds_shm 兜底显式配置 SHM；拼错报错。"""
    assert DEFAULT_TRANSPORT == 'zenoh'
    context = LaunchContext()
    context.environment.update(RMW_IMPLEMENTATION='rmw_fastrtps_cpp', ROS_DOMAIN_ID='73')
    for action in transport_actions('zenoh'):
        action.execute(context)
    assert context.environment['RMW_IMPLEMENTATION'] == 'rmw_zenoh_cpp'
    assert context.environment['ROS_DOMAIN_ID'] == '73'

    for action in transport_actions('fastdds_shm', '/new/profile.xml'):
        action.execute(context)
    assert context.environment['RMW_IMPLEMENTATION'] == 'rmw_fastrtps_cpp'
    assert context.environment['FASTRTPS_DEFAULT_PROFILES_FILE'] == '/new/profile.xml'
    with pytest.raises(ValueError, match='shm_profile'):
        transport_actions('fastdds_shm')
    with pytest.raises(ValueError, match='transport'):
        transport_actions('typo')


@pytest.mark.parametrize('transport', ['inherit', 'zenoh', 'fastdds_shm'])
def test_capture_resolver_respects_transport(monkeypatch, transport):
    """真实相机 resolver 继承或按参数设置环境，不互相覆盖。"""
    module = load_launch('rgbd_capture')
    share = ROOT/'ros2_ws/src/vision_depth'
    monkeypatch.setattr(module, 'get_package_share_directory', lambda name: str(share))
    monkeypatch.setattr(module, 'PythonLaunchDescriptionSource', lambda *args: None)
    monkeypatch.setattr(module, 'IncludeLaunchDescription', lambda *a, **k: OpaqueFunction(function=lambda c: []))
    context = LaunchContext()
    context.environment['RMW_IMPLEMENTATION'] = 'rmw_cyclonedds_cpp'
    context.environment['FASTRTPS_DEFAULT_PROFILES_FILE'] = '/parent.xml'
    context.launch_configurations.update({key: '' for key in module.PASSTHROUGH_ARGS})
    context.launch_configurations.update(transport=transport, mode='aligned', config_file=str(share/'config/rgbd_capture.yaml'))
    for action in module._resolve(context):
        action.execute(context)
    expected = {'inherit': 'rmw_cyclonedds_cpp', 'zenoh': 'rmw_zenoh_cpp', 'fastdds_shm': 'rmw_fastrtps_cpp'}[transport]
    assert context.environment['RMW_IMPLEMENTATION'] == expected
    assert context.environment['FASTRTPS_DEFAULT_PROFILES_FILE'] == (
        str(share/'config/fastdds_shm_only.xml') if transport == 'fastdds_shm' else '/parent.xml')


@pytest.mark.parametrize('transport', ['inherit', 'zenoh', 'fastdds_shm'])
def test_viewer_forwards_transport_with_scoped_camera_config(monkeypatch, transport):
    """相机子入口收到同一个 transport，子配置不会覆盖查看器配置。"""
    module = load_launch('rgbd_side_viewer')
    share = '/tmp/handoff-share'
    seen = []
    monkeypatch.setattr(module, 'get_package_share_directory', lambda name: share)
    monkeypatch.setattr(module, 'PythonLaunchDescriptionSource', lambda *args: None)

    def include(*args, launch_arguments):
        """模拟子 launch，但记录实参并改动自己的 config_file。"""
        arguments = dict(launch_arguments)

        def child(context):
            """在真实 launch 上下文中求 transport。"""
            seen.append(LaunchConfiguration('transport').perform(context))
            assert arguments['transport'].perform(context) == transport
            return [SetLaunchConfiguration('config_file', '/child.yaml')]
        return OpaqueFunction(function=child)

    monkeypatch.setattr(module, 'IncludeLaunchDescription', include)
    monkeypatch.setattr(module, '_viewer', lambda context: seen.append((
        LaunchConfiguration('config_file').perform(context), context.environment['RMW_IMPLEMENTATION'])) or [])
    service = LaunchService()
    description = module.generate_launch_description()
    description.entities.insert(0, SetLaunchConfiguration('transport', transport))
    monkeypatch.setenv('RMW_IMPLEMENTATION', 'rmw_cyclonedds_cpp')
    service.include_launch_description(description)
    assert service.run() == 0
    expected = {'inherit': 'rmw_cyclonedds_cpp', 'zenoh': 'rmw_zenoh_cpp', 'fastdds_shm': 'rmw_fastrtps_cpp'}[transport]
    assert seen == [transport, (share+'/config/rgbd_side_viewer.yaml', expected)]


def test_domain_actions_validation_and_inherit():
    """通信域工具函数默认 74，支持 0..232 与 inherit，非法值直接报错。"""
    assert DEFAULT_ARM_DOMAIN_ID == '74'
    context = LaunchContext()
    context.environment['ROS_DOMAIN_ID'] = '97'
    for action in domain_actions('74'):
        action.execute(context)
    assert context.environment['ROS_DOMAIN_ID'] == '74'
    assert domain_actions('inherit') == []
    for bad in ('abc', '-1', '233', ''):
        with pytest.raises(ValueError, match='ros_domain_id'):
            domain_actions(bad)


@pytest.mark.parametrize('domain_arg,expected', [(None, '74'), ('88', '88'), ('inherit', '97')])
def test_rgbd_arm_launch_fixes_domain_74_and_propagates_to_scoped_camera(monkeypatch, domain_arg, expected):
    """rgbd_arm.launch.py 默认覆盖父环境 ROS_DOMAIN_ID=74 并穿透到作用域相机与视觉节点。"""
    module = load_launch('rgbd_arm')
    share = str(ROOT/'ros2_ws/src/vision_depth')
    seen = {}
    monkeypatch.setattr(module, 'get_package_share_directory', lambda name: share)
    monkeypatch.setattr(module, 'PythonLaunchDescriptionSource', lambda *args: None)
    monkeypatch.setattr(
        module,
        'IncludeLaunchDescription',
        lambda *args, **kwargs: OpaqueFunction(
            function=lambda ctx: seen.__setitem__('camera_domain', ctx.environment.get('ROS_DOMAIN_ID')) or []
        ),
    )
    monkeypatch.setattr(
        module,
        '_arm_node',
        lambda ctx: seen.__setitem__('node_domain', ctx.environment.get('ROS_DOMAIN_ID')) or [],
    )
    service = LaunchService()
    description = module.generate_launch_description()
    if domain_arg is not None:
        description.entities.insert(0, SetLaunchConfiguration('ros_domain_id', domain_arg))
    monkeypatch.setenv('ROS_DOMAIN_ID', '97')
    service.include_launch_description(description)
    assert service.run() == 0
    assert seen == {'camera_domain': expected, 'node_domain': expected}

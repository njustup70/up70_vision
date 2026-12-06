"""无 ROS2 环境下（如 Windows）对视觉开关、GUI 空格键与主逻辑适配器的闭环测试。"""
import asyncio
from dataclasses import dataclass
import importlib
import importlib.util
from pathlib import Path
import sys
import threading
import time
from types import ModuleType, SimpleNamespace as NS

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _install_ros_stubs(monkeypatch):
    """注入最小 ROS2 桩模块并确保测试后清理 vision_depth / MainLogic 缓存。"""
    for mod_name in list(sys.modules):
        if (mod_name == 'vision_depth' or mod_name.startswith('vision_depth.') or
                mod_name == 'MainLogic.adapters.rgbd'):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)

    class StubNode:
        """提供参数、订阅、发布、服务与客户端记录的最小 Node。"""

        def __init__(self, name):
            self.name = name
            self.params = {}
            self.pubs = {}
            self.subs = {}
            self.services = {}
            self.clients = []
            self.logs = []
            self.destroyed = False

        def declare_parameter(self, name, value):
            self.params[name] = value

        def get_parameter(self, name):
            return NS(value=self.params[name])

        def create_publisher(self, msg_type, topic, qos):
            pub = NS(topic=topic, qos=qos, messages=[])
            pub.publish = pub.messages.append
            self.pubs[topic] = pub
            return pub

        def create_subscription(self, msg_type, topic, cb, qos):
            sub = NS(topic=topic, cb=cb, qos=qos)
            self.subs[topic] = sub
            return sub

        def create_service(self, srv_type, name, cb):
            srv = NS(srv_type=srv_type, name=name, cb=cb)
            self.services[name] = srv
            return srv

        def create_client(self, srv_type, name):
            node = self

            class Client:
                def service_is_ready(self):
                    return name in node.services

                def call_async(self, req):
                    resp = SetBool.Response()
                    result = node.services[name].cb(req, resp)
                    return NS(done=lambda: True, cancel=lambda: None, result=lambda: result)

            client = Client()
            self.clients.append(client)
            return client

        def destroy_client(self, client):
            if client in self.clients:
                self.clients.remove(client)

        def destroy_subscription(self, sub):
            pass

        def destroy_node(self):
            self.destroyed = True

        def get_logger(self):
            logs = self.logs
            return NS(
                info=lambda msg: logs.append(('info', msg)),
                warning=lambda msg: logs.append(('warning', msg)),
                error=lambda msg: logs.append(('error', msg)),
            )

    @dataclass
    class Stamp:
        sec: int = 0
        nanosec: int = 0

    @dataclass
    class Header:
        stamp: Stamp = None
        frame_id: str = ''

        def __post_init__(self):
            if self.stamp is None:
                self.stamp = Stamp()

    @dataclass
    class Point:
        x: float = 0.0
        y: float = 0.0
        z: float = 0.0

    @dataclass
    class Quaternion:
        x: float = 0.0
        y: float = 0.0
        z: float = 0.0
        w: float = 1.0

    @dataclass
    class Pose:
        position: Point = None
        orientation: Quaternion = None

        def __post_init__(self):
            if self.position is None:
                self.position = Point()
            if self.orientation is None:
                self.orientation = Quaternion()

    @dataclass
    class PoseWithCovariance:
        pose: Pose = None

        def __post_init__(self):
            if self.pose is None:
                self.pose = Pose()

    @dataclass
    class Hypothesis:
        class_id: str = ''
        score: float = 0.0

    @dataclass
    class ObjectHypothesisWithPose:
        hypothesis: Hypothesis = None
        pose: PoseWithCovariance = None

        def __post_init__(self):
            if self.hypothesis is None:
                self.hypothesis = Hypothesis()
            if self.pose is None:
                self.pose = PoseWithCovariance()

    @dataclass
    class BoundingBox3D:
        center: Pose = None
        size: Point = None

        def __post_init__(self):
            if self.center is None:
                self.center = Pose()
            if self.size is None:
                self.size = Point()

    @dataclass
    class Detection3D:
        header: Header = None
        results: list = None
        bbox: BoundingBox3D = None
        id: str = ''

        def __post_init__(self):
            if self.header is None:
                self.header = Header()
            if self.results is None:
                self.results = []
            if self.bbox is None:
                self.bbox = BoundingBox3D()

    @dataclass
    class RgbdCandidate:
        COLOR_UNKNOWN = 0
        COLOR_RED = 1
        COLOR_BLUE = 2
        COLOR_MIXED = 3
        detection: Detection3D = None
        class_id: int = 0
        color_id: int = 0

    @dataclass
    class RgbdCandidateArray:
        header: Header = None
        candidates: list = None

        def __post_init__(self):
            if self.header is None:
                self.header = Header()
            if self.candidates is None:
                self.candidates = []

    @dataclass
    class Duration:
        sec: int = 0
        nanosec: int = 0

    @dataclass
    class Marker:
        SPHERE = 2
        TEXT_VIEW_FACING = 9
        ARROW = 0
        ADD = 0
        DELETEALL = 3
        header: Header = None
        ns: str = ''
        id: int = 0
        type: int = 0
        action: int = 0
        pose: Pose = None
        scale: Point = None
        color: object = None
        lifetime: Duration = None
        points: list = None
        text: str = ''

        def __post_init__(self):
            if self.header is None:
                self.header = Header()
            if self.pose is None:
                self.pose = Pose()
            if self.scale is None:
                self.scale = Point()
            if self.color is None:
                self.color = NS(a=1.0, r=0.0, g=0.0, b=0.0)
            if self.lifetime is None:
                self.lifetime = Duration()
            if self.points is None:
                self.points = []

    @dataclass
    class MarkerArray:
        markers: list = None

        def __post_init__(self):
            if self.markers is None:
                self.markers = []

    class SetBool:
        @dataclass
        class Request:
            data: bool = False

        @dataclass
        class Response:
            success: bool = False
            message: str = ''

    state = {'ok': True}
    rclpy_mod = ModuleType('rclpy')
    rclpy_mod.init = lambda args=None: state.update(ok=True)
    rclpy_mod.ok = lambda: state['ok']
    rclpy_mod.spin_once = lambda node, timeout_sec=0.0: None
    rclpy_mod.shutdown = lambda: state.update(ok=False)

    node_mod = ModuleType('rclpy.node')
    node_mod.Node = StubNode

    qos_mod = ModuleType('rclpy.qos')
    qos_mod.QoSProfile = lambda **kwargs: NS(**kwargs)
    qos_mod.ReliabilityPolicy = qos_mod.QoSReliabilityPolicy = NS(RELIABLE=1, BEST_EFFORT=2)
    qos_mod.DurabilityPolicy = qos_mod.QoSDurabilityPolicy = NS(VOLATILE=1)
    qos_mod.HistoryPolicy = qos_mod.QoSHistoryPolicy = NS(KEEP_LAST=1)

    sensor_mod = ModuleType('sensor_msgs')
    sensor_msg_mod = ModuleType('sensor_msgs.msg')
    sensor_msg_mod.CameraInfo = object
    sensor_msg_mod.Image = object

    std_srvs_mod = ModuleType('std_srvs')
    std_srvs_srv = ModuleType('std_srvs.srv')
    std_srvs_srv.SetBool = SetBool

    std_msgs_mod = ModuleType('std_msgs')
    std_msgs_msg = ModuleType('std_msgs.msg')
    std_msgs_msg.Header = Header

    builtin_mod = ModuleType('builtin_interfaces')
    builtin_msg = ModuleType('builtin_interfaces.msg')
    builtin_msg.Duration = Duration

    geom_mod = ModuleType('geometry_msgs')
    geom_msg = ModuleType('geometry_msgs.msg')
    geom_msg.Point = Point

    vision_msgs_mod = ModuleType('vision_msgs')
    vision_msgs_msg = ModuleType('vision_msgs.msg')
    vision_msgs_msg.Detection3D = Detection3D
    vision_msgs_msg.ObjectHypothesisWithPose = ObjectHypothesisWithPose

    vision_if_mod = ModuleType('vision_interfaces')
    vision_if_msg = ModuleType('vision_interfaces.msg')
    vision_if_msg.RgbdCandidate = RgbdCandidate
    vision_if_msg.RgbdCandidateArray = RgbdCandidateArray

    vis_msgs_mod = ModuleType('visualization_msgs')
    vis_msgs_msg = ModuleType('visualization_msgs.msg')
    vis_msgs_msg.Marker = Marker
    vis_msgs_msg.MarkerArray = MarkerArray

    stubs = {
        'rclpy': rclpy_mod,
        'rclpy.node': node_mod,
        'rclpy.qos': qos_mod,
        'sensor_msgs': sensor_mod,
        'sensor_msgs.msg': sensor_msg_mod,
        'std_srvs': std_srvs_mod,
        'std_srvs.srv': std_srvs_srv,
        'std_msgs': std_msgs_mod,
        'std_msgs.msg': std_msgs_msg,
        'builtin_interfaces': builtin_mod,
        'builtin_interfaces.msg': builtin_msg,
        'geometry_msgs': geom_mod,
        'geometry_msgs.msg': geom_msg,
        'vision_msgs': vision_msgs_mod,
        'vision_msgs.msg': vision_msgs_msg,
        'vision_interfaces': vision_if_mod,
        'vision_interfaces.msg': vision_if_msg,
        'visualization_msgs': vis_msgs_mod,
        'visualization_msgs.msg': vis_msgs_msg,
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return SetBool, Marker


def _make_rgbd_pair(stamp_sec, depth_mm=600):
    """构造可被 SidePipeline 解码的 160x120 彩色与深度图像消息。"""
    color = np.zeros((120, 160, 3), np.uint8)
    color[20:100, 30:130] = (0, 0, 255)
    depth = np.full((120, 160), depth_mm, np.uint16)
    ci = NS(
        width=160, height=120,
        header=NS(frame_id='camera_color_optical_frame', stamp=NS(sec=stamp_sec, nanosec=0)),
        distortion_model='plumb_bob',
        k=[200.0, 0.0, 80.0, 0.0, 200.0, 60.0, 0.0, 0.0, 1.0],
        d=[0.0] * 5,
        r=np.eye(3).ravel().tolist(),
        p=[0.0] * 12,
        binning_x=0, binning_y=0,
        roi=NS(x_offset=0, y_offset=0, width=0, height=0),
    )
    color_msg = NS(
        width=160, height=120, step=160 * 3, encoding='bgr8', is_bigendian=False,
        data=color.tobytes(),
        header=NS(frame_id='camera_color_optical_frame', stamp=NS(sec=stamp_sec, nanosec=0)),
    )
    depth_msg = NS(
        width=160, height=120, step=160 * 2, encoding='16UC1', is_bigendian=False,
        data=depth.tobytes(),
        header=NS(frame_id='camera_color_optical_frame', stamp=NS(sec=stamp_sec, nanosec=0)),
    )
    return ci, color_msg, depth_msg


def _test_switch_end_to_end_for_paths(monkeypatch, tmp_path, vision_depth_root, mainlogic_root):
    """用无 ROS 桩验证视觉节点与主逻辑适配器的完整开关闭环。"""
    SetBool, Marker = _install_ros_stubs(monkeypatch)
    if vision_depth_root.parent.name == 'vision_lib':
        monkeypatch.syspath_prepend(str(vision_depth_root.parent))
    else:
        monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.syspath_prepend(str(vision_depth_root))
    monkeypatch.syspath_prepend(str(mainlogic_root))
    importlib.invalidate_caches()

    from vision.types import Detection
    viewer_mod = importlib.import_module('vision_depth.rgbd_side_viewer')
    rgbd_mod = importlib.import_module('MainLogic.adapters.rgbd')

    class StubDetector:
        def detect(self, image):
            return [Detection((30, 20, 130, 100), 'block', 0, 0.92)]

    monkeypatch.setattr(
        viewer_mod, 'checked_detector',
        lambda *args, **kwargs: (StubDetector(), {'stub': True}),
    )
    orig_init = viewer_mod.RgbdSideViewer.__init__

    def patched_init(self):
        orig_init(self)

    # 注入参数里的 output_dir 和 color_thresholds_file 避免污染仓库 output/
    orig_declare = sys.modules['rclpy.node'].Node.declare_parameter

    def custom_declare(self, name, value):
        if name == 'output_dir':
            value = str(tmp_path / 'realtime_side')
        elif name == 'color_thresholds_file':
            value = str(ROOT / 'configs/color_thresholds.yaml')
        orig_declare(self, name, value)

    monkeypatch.setattr(sys.modules['rclpy.node'].Node, 'declare_parameter', custom_declare)

    viewer_node = viewer_mod.RgbdSideViewer()
    try:
        # 1. 默认关闭，不消费图像入队，不发候选
        assert viewer_node.enabled is False
        assert '/rgbd_side/set_enabled' in viewer_node.services

        adapter_node = sys.modules['rclpy.node'].Node('mainlogic_stub')
        adapter_node.services['/rgbd_side/set_enabled'] = viewer_node.services['/rgbd_side/set_enabled']
        adapter = rgbd_mod.RgbdAdapter(adapter_node)

        # 把视觉端发布的消息转发给主逻辑适配器
        orig_publish = viewer_node.publisher.detections.publish

        def bridge_publish(msg):
            orig_publish(msg)
            adapter._receive(msg)

        viewer_node.publisher.detections.publish = bridge_publish

        # 未发布过时调用 disable，不补发空帧，主逻辑首次启用仍为 waiting
        resp = SetBool.Response()
        viewer_node._handle_set_enabled(SetBool.Request(data=False), resp)
        assert resp.success is True
        assert viewer_node.publisher.detections.messages == []
        assert viewer_node.publisher.markers.messages == []
        assert adapter.snapshot().status == 'waiting'

        # 关闭状态下持续喂入相机消息：相机保持接收统计，但 sync 队列不入队、不计算
        ci, color_msg, depth_msg = _make_rgbd_pair(10)
        viewer_node.subs['/camera/color/camera_info'].cb(ci)
        viewer_node.subs['/camera/depth/camera_info'].cb(ci)
        viewer_node.subs['/camera/color/image_raw'].cb(color_msg)
        viewer_node.subs['/camera/depth/image_raw'].cb(depth_msg)
        assert viewer_node.sync.counts['color_received'] == 0
        out, text = viewer_node.step()
        assert out is None and 'DISABLED' in text

        # 2. 通过适配器开启视觉
        assert asyncio.run(adapter.enable()) is True
        assert viewer_node.enabled is True
        assert adapter.enabled is True
        assert adapter.snapshot().status == 'waiting'

        # 喂入一对新图并等待后台 worker 完成
        ci2, color2, depth2 = _make_rgbd_pair(11)
        viewer_node.subs['/camera/color/image_raw'].cb(color2)
        viewer_node.subs['/camera/depth/image_raw'].cb(depth2)
        ci3, color3, depth3 = _make_rgbd_pair(12)
        viewer_node.subs['/camera/color/image_raw'].cb(color3)
        viewer_node.subs['/camera/depth/image_raw'].cb(depth3)

        deadline = time.monotonic() + 3.0
        while adapter.snapshot().status != 'active' and time.monotonic() < deadline:
            viewer_node.step()
            time.sleep(0.01)

        snap = adapter.snapshot()
        assert snap.status == 'active'
        assert len(snap.candidates) == 1
        assert snap.candidates[0].class_name == 'block'
        assert snap.candidates[0].position_m[2] == pytest.approx(0.6, abs=0.02)

        # 3. 通过适配器关闭：视觉撤销一次候选并清空 RViz markers，主逻辑立即变成 disabled
        msgs_before = len(viewer_node.publisher.detections.messages)
        markers_before = len(viewer_node.publisher.markers.messages)
        assert asyncio.run(adapter.disable()) is True
        assert viewer_node.enabled is False
        assert adapter.snapshot().status == 'disabled'
        assert adapter.snapshot().candidates == ()
        assert len(viewer_node.publisher.detections.messages) == msgs_before + 1
        assert viewer_node.publisher.detections.messages[-1].candidates == []
        assert len(viewer_node.publisher.markers.messages) == markers_before + 1
        assert [m.action for m in viewer_node.publisher.markers.messages[-1].markers] == [Marker.DELETEALL]

        # 4. 重复关闭不重复发空消息
        assert asyncio.run(adapter.disable()) is True
        assert len(viewer_node.publisher.detections.messages) == msgs_before + 1

        # 5. 关闭期间若有在途慢任务完成，结果也必须失效不能发布
        assert asyncio.run(adapter.enable()) is True
        entered = threading.Event()
        release = threading.Event()
        orig_process = viewer_node.worker.process

        def slow_process(job):
            entered.set()
            release.wait(2.0)
            return orig_process(job)

        viewer_node.worker.process = slow_process
        ci4, color4, depth4 = _make_rgbd_pair(13)
        viewer_node.subs['/camera/color/image_raw'].cb(color4)
        viewer_node.subs['/camera/depth/image_raw'].cb(depth4)
        ci5, color5, depth5 = _make_rgbd_pair(14)
        viewer_node.subs['/camera/color/image_raw'].cb(color5)
        viewer_node.subs['/camera/depth/image_raw'].cb(depth5)
        viewer_node.step()
        assert entered.wait(2.0)

        assert asyncio.run(adapter.disable()) is True
        release.set()
        time.sleep(0.05)
        viewer_node.step()
        assert adapter.snapshot().status == 'disabled'
        assert viewer_node.publisher.active is False

        adapter.close()
    finally:
        viewer_node.close()


def test_switch_end_to_end_main_repo(monkeypatch, tmp_path):
    """验证主仓库 ros2_ws/src/vision_depth 与 integration/driverlogic 闭环。"""
    if importlib.util.find_spec('rclpy') is not None:
        pytest.skip('real rclpy installed; covered by ROS integration tests')
    _test_switch_end_to_end_for_paths(
        monkeypatch, tmp_path,
        ROOT / 'ros2_ws/src/vision_depth',
        ROOT / 'integration/driverlogic',
    )


def test_switch_end_to_end_handoff_worktree(monkeypatch, tmp_path):
    """若存在独立交付包工作树，直接验证交付包自身代码的开关闭环。"""
    if importlib.util.find_spec('rclpy') is not None:
        pytest.skip('real rclpy installed; handoff validation skips stub mode')
    handoff = Path('D:/up70/up70_vision-rgbd-handoff')
    if not (handoff / 'vision_lib/vision_depth').is_dir():
        pytest.skip('handoff sibling worktree not present')
    _test_switch_end_to_end_for_paths(
        monkeypatch, tmp_path,
        handoff / 'vision_lib/vision_depth',
        handoff / 'mainlogic',
    )


def test_gui_space_key_calls_service_and_launch_start_enabled(monkeypatch, tmp_path):
    """验证 GUI 空格键走真实 SetBool service 切换，以及 launch 的 start_enabled 参数校验。"""
    if importlib.util.find_spec('rclpy') is not None:
        pytest.skip('real rclpy installed; covered by ROS integration tests')
    SetBool, _ = _install_ros_stubs(monkeypatch)
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.syspath_prepend(str(ROOT / 'ros2_ws/src/vision_depth'))

    from vision.types import Detection
    viewer_mod = importlib.import_module('vision_depth.rgbd_side_viewer')

    monkeypatch.setattr(
        viewer_mod, 'checked_detector',
        lambda *args, **kwargs: (NS(detect=lambda img: [Detection((0, 0, 10, 10), 'block', 0, 0.9)]), {'stub': True}),
    )
    orig_declare = sys.modules['rclpy.node'].Node.declare_parameter

    def custom_declare(self, name, value):
        if name == 'output_dir':
            value = str(tmp_path / 'gui_side')
        elif name == 'color_thresholds_file':
            value = str(ROOT / 'configs/color_thresholds.yaml')
        orig_declare(self, name, value)

    monkeypatch.setattr(sys.modules['rclpy.node'].Node, 'declare_parameter', custom_declare)
    monkeypatch.setenv('DISPLAY', ':0')
    monkeypatch.setattr(viewer_mod.cv2, 'namedWindow', lambda *a, **kw: None)
    monkeypatch.setattr(viewer_mod.cv2, 'imshow', lambda *a, **kw: None)
    monkeypatch.setattr(viewer_mod.cv2, 'getWindowProperty', lambda *a, **kw: 1)
    monkeypatch.setattr(viewer_mod.cv2, 'destroyAllWindows', lambda: None)

    seen_enabled = []
    keys = iter([ord(' '), ord(' '), ord('q')])
    node_holder = []

    def factory():
        node = viewer_mod.RgbdSideViewer()
        node_holder.append(node)
        return node

    def fake_wait_key(_delay):
        seen_enabled.append(node_holder[0].enabled)
        return next(keys)

    monkeypatch.setattr(viewer_mod.cv2, 'waitKey', fake_wait_key)
    rc = viewer_mod.run_window(factory)
    assert rc == 0
    # 初始 False -> 第一次空格后 True -> 第二次空格后 False（退出前最后一帧）
    assert seen_enabled == [False, True, False]
    assert node_holder[0].counts['enabled_calls'] == 1
    assert node_holder[0].counts['disabled_calls'] == 1

    # 校验 launch 文件 _viewer 对 start_enabled 的解析与异常校验
    launch_mod = ModuleType('launch')
    launch_actions_mod = ModuleType('launch.actions')
    launch_cond_mod = ModuleType('launch.conditions')
    launch_src_mod = ModuleType('launch.launch_description_sources')
    launch_sub_mod = ModuleType('launch.substitutions')
    launch_ros_mod = ModuleType('launch_ros')
    launch_ros_act_mod = ModuleType('launch_ros.actions')
    ament_mod = ModuleType('ament_index_python')
    ament_pkg_mod = ModuleType('ament_index_python.packages')

    cfg_values = {'config_file': '/tmp/viewer.yaml', 'weights': '', 'headless': '', 'start_enabled': 'true', 'max_runtime_s': ''}

    class FakeLaunchConfiguration:
        def __init__(self, key):
            self.key = key

        def perform(self, context):
            return context[self.key]

    launch_mod.LaunchDescription = lambda actions: actions
    launch_actions_mod.DeclareLaunchArgument = lambda *a, **kw: None
    launch_actions_mod.GroupAction = lambda **kw: None
    launch_actions_mod.IncludeLaunchDescription = lambda *a, **kw: None
    launch_actions_mod.SetEnvironmentVariable = lambda *a, **kw: None
    launch_actions_mod.OpaqueFunction = lambda **kw: None
    launch_cond_mod.IfCondition = lambda *a, **kw: None
    launch_src_mod.PythonLaunchDescriptionSource = lambda *a, **kw: None
    launch_sub_mod.LaunchConfiguration = FakeLaunchConfiguration
    launch_ros_act_mod.Node = lambda **kw: kw
    ament_pkg_mod.get_package_share_directory = lambda _: str(ROOT / 'ros2_ws/src/vision_depth')

    for name, mod in (
        ('launch', launch_mod), ('launch.actions', launch_actions_mod),
        ('launch.conditions', launch_cond_mod), ('launch.launch_description_sources', launch_src_mod),
        ('launch.substitutions', launch_sub_mod), ('launch_ros', launch_ros_mod),
        ('launch_ros.actions', launch_ros_act_mod), ('ament_index_python', ament_mod),
        ('ament_index_python.packages', ament_pkg_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    spec = importlib.util.spec_from_file_location(
        'viewer_launch_stub_test', ROOT / 'ros2_ws/src/vision_depth/launch/rgbd_side_viewer.launch.py')
    lmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lmod)

    nodes = lmod._viewer(cfg_values)
    assert nodes[0]['parameters'][1] == {'start_enabled': True}
    nodes_false = lmod._viewer({**cfg_values, 'start_enabled': 'false'})
    assert nodes_false[0]['parameters'][1] == {'start_enabled': False}
    with pytest.raises(ValueError, match='start_enabled'):
        lmod._viewer({**cfg_values, 'start_enabled': 'invalid'})

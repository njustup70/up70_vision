"""无 ROS2 环境下（如 Windows）对 D435i 机械臂节点 Trigger 拍照、按键触发、话题发布及 launch 的测试。"""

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


def _install_arm_ros_stubs(monkeypatch):
    """注入含 Trigger / SetBool / ArmTargets / MarkerArray 的最小 ROS2 桩模块。"""
    for mod_name in list(sys.modules):
        if mod_name == 'vision_depth' or mod_name.startswith('vision_depth.'):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)

    class StubNode:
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

        def create_subscription(self, msg_type, topic, cb, qos, **kwargs):
            sub = NS(topic=topic, cb=cb, qos=qos)
            self.subs[topic] = sub
            return sub

        def create_service(self, srv_type, name, cb, **kwargs):
            srv = NS(srv_type=srv_type, name=name, cb=cb)
            self.services[name] = srv
            return srv

        def create_client(self, srv_type, name):
            node = self

            class Client:
                def service_is_ready(self):
                    return name in node.services

                def call_async(self, req):
                    resp = srv_type.Response()
                    # 在测试里通过后台线程执行，模拟真实 MultiThreadedExecutor 不阻塞 GUI 主线程。
                    holder = {'done': False, 'res': None}

                    def run():
                        holder['res'] = node.services[name].cb(req, resp)
                        holder['done'] = True

                    threading.Thread(target=run, daemon=True).start()
                    return NS(done=lambda: holder['done'], cancel=lambda: None, result=lambda: holder['res'])

            client = Client()
            self.clients.append(client)
            return client

        def destroy_client(self, client):
            if client in self.clients:
                self.clients.remove(client)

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
    class Vector3:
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
    class ArmTargets:
        STATE_UNKNOWN = 0
        header: Header = None
        timestamp_ns: int = 0
        left_top_valid: bool = False
        left_top_center: Point = None
        left_top_normal: Vector3 = None
        right_top_valid: bool = False
        right_top_center: Point = None
        right_top_normal: Vector3 = None
        left_block_state: int = 0
        right_block_state: int = 0
        left_block_valid: bool = False
        right_block_valid: bool = False
        left_top_confidence: float = 0.0
        right_top_confidence: float = 0.0
        left_block_label: str = ''
        right_block_label: str = ''
        status_text: str = ''

        def __post_init__(self):
            self.header = self.header or Header()
            self.left_top_center = self.left_top_center or Point()
            self.left_top_normal = self.left_top_normal or Vector3()
            self.right_top_center = self.right_top_center or Point()
            self.right_top_normal = self.right_top_normal or Vector3()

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
            self.header = self.header or Header()
            self.pose = self.pose or Pose()
            self.scale = self.scale or Point()
            self.color = self.color or NS(a=1.0, r=0.0, g=0.0, b=0.0)
            self.lifetime = self.lifetime or Duration()
            self.points = self.points or []

    @dataclass
    class MarkerArray:
        markers: list = None

        def __post_init__(self):
            self.markers = self.markers or []

    class SetBool:
        @dataclass
        class Request:
            data: bool = False

        @dataclass
        class Response:
            success: bool = False
            message: str = ''

    class Trigger:
        @dataclass
        class Request:
            pass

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
    std_srvs_srv.Trigger = Trigger

    std_msgs_mod = ModuleType('std_msgs')
    std_msgs_msg = ModuleType('std_msgs.msg')
    std_msgs_msg.Header = Header

    builtin_mod = ModuleType('builtin_interfaces')
    builtin_msg = ModuleType('builtin_interfaces.msg')
    builtin_msg.Duration = Duration

    geom_mod = ModuleType('geometry_msgs')
    geom_msg = ModuleType('geometry_msgs.msg')
    geom_msg.Point = Point
    geom_msg.Vector3 = Vector3

    vision_msgs_mod = ModuleType('vision_msgs')
    vision_msgs_msg = ModuleType('vision_msgs.msg')
    vision_msgs_msg.Detection3D = object
    vision_msgs_msg.ObjectHypothesisWithPose = object

    @dataclass
    class RgbdCandidate:
        COLOR_UNKNOWN = 0
        COLOR_RED = 1
        COLOR_BLUE = 2
        COLOR_MIXED = 3

    vision_if_mod = ModuleType('vision_interfaces')
    vision_if_msg = ModuleType('vision_interfaces.msg')
    vision_if_msg.ArmTargets = ArmTargets
    vision_if_msg.RgbdCandidate = RgbdCandidate
    vision_if_msg.RgbdCandidateArray = object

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
    return Trigger, SetBool


def _make_d435i_overhead_frame(stamp_sec: int, ground_z_mm=1600, top_z_mm=1050):
    """构造 320x240 俯视 D435i 对齐彩深消息（含左塔顶、右红蓝横放地面块）。"""
    w, h = 320, 240
    color = np.full((h, w, 3), 120, dtype=np.uint8)
    depth = np.full((h, w), ground_z_mm, dtype=np.uint16)

    # 左上区域放一个 200mm 塔顶（离地 550mm -> z=1050mm）
    # (u1, v1, u2, v2) = (50, 40, 110, 100)
    depth[40:100, 50:110] = top_z_mm
    color[40:70, 50:110] = (0, 0, 220)
    color[70:100, 50:110] = (220, 0, 0)

    # 右下区域放一个 200mm 地面块（离地 200mm -> z=1400mm，左红右蓝）
    # (u1, v1, u2, v2) = (200, 130, 250, 180)
    depth[130:180, 200:250] = ground_z_mm - 200
    color[130:180, 200:225] = (0, 0, 220)
    color[130:180, 225:250] = (220, 0, 0)

    info = NS(
        width=w, height=h,
        header=NS(frame_id='camera_color_optical_frame', stamp=NS(sec=stamp_sec, nanosec=0)),
        distortion_model='plumb_bob',
        k=[300.0, 0.0, 160.0, 0.0, 300.0, 120.0, 0.0, 0.0, 1.0],
        d=[0.0] * 5,
        r=np.eye(3).ravel().tolist(),
        p=[0.0] * 12,
        binning_x=0, binning_y=0,
        roi=NS(x_offset=0, y_offset=0, width=0, height=0),
    )
    c_msg = NS(
        width=w, height=h, step=w * 3, encoding='bgr8', is_bigendian=False,
        data=color.tobytes(),
        header=NS(frame_id='camera_color_optical_frame', stamp=NS(sec=stamp_sec, nanosec=0)),
    )
    d_msg = NS(
        width=w, height=h, step=w * 2, encoding='16UC1', is_bigendian=False,
        data=depth.tobytes(),
        header=NS(frame_id='camera_color_optical_frame', stamp=NS(sec=stamp_sec, nanosec=0)),
    )
    return info, c_msg, d_msg


def test_rgbd_arm_node_standby_trigger_and_publish(monkeypatch, tmp_path):
    """验证节点默认待机不乱发、Trigger 拍照清空旧帧连拍 3 帧并发布一次 /rgbd_arm/targets。"""
    if importlib.util.find_spec('rclpy') is not None:
        pytest.skip('real rclpy installed; covered by ROS environment')
    Trigger, _ = _install_arm_ros_stubs(monkeypatch)
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.syspath_prepend(str(ROOT / 'ros2_ws/src/vision_depth'))
    importlib.invalidate_caches()

    from vision.types import Detection
    arm_mod = importlib.import_module('vision_depth.rgbd_arm_node')

    class StubDetector:
        def detect(self, image):
            return [
                Detection((50, 40, 110, 100), 'top', 1, 0.95),
                Detection((200, 130, 250, 180), 'top', 1, 0.90),
            ]

    monkeypatch.setattr(
        arm_mod, 'checked_detector',
        lambda *args, **kwargs: (StubDetector(), {'stub': True}),
    )
    orig_declare = sys.modules['rclpy.node'].Node.declare_parameter

    def custom_declare(self, name, value):
        if name == 'output_dir':
            value = str(tmp_path / 'arm_out')
        elif name == 'arm_config_file':
            value = str(ROOT / 'configs/arm_vision.yaml')
        elif name == 'burst_frames':
            value = 3
        orig_declare(self, name, value)

    monkeypatch.setattr(sys.modules['rclpy.node'].Node, 'declare_parameter', custom_declare)

    node = arm_mod.RgbdArmNode()
    try:
        # 1. 默认待机：收流但不入队计算，也不发布话题
        info, c1, d1 = _make_d435i_overhead_frame(10)
        node.subs['/camera/color/camera_info'].cb(info)
        node.subs['/camera/aligned_depth_to_color/camera_info'].cb(info)
        node.subs['/camera/color/image_raw'].cb(c1)
        node.subs['/camera/aligned_depth_to_color/image_raw'].cb(d1)
        assert node.sync.counts['color_received'] == 0
        assert node.pubs['/rgbd_arm/targets'].messages == []

        # 2. 在后台线程发起 Trigger 调用，期间喂入 3 帧新图（时间戳 11, 12, 13）
        resp_box = []

        def call_trigger():
            resp = Trigger.Response()
            node.services['/rgbd_arm/capture'].cb(Trigger.Request(), resp)
            resp_box.append(resp)

        t = threading.Thread(target=call_trigger, daemon=True)
        t.start()

        deadline = time.monotonic() + 2.0
        while node._active_capture is None and time.monotonic() < deadline:
            time.sleep(0.005)
        assert node._active_capture is not None

        for sec in (11, 12, 13, 14):
            _, c_msg, d_msg = _make_d435i_overhead_frame(sec)
            node.subs['/camera/color/image_raw'].cb(c_msg)
            node.subs['/camera/aligned_depth_to_color/image_raw'].cb(d_msg)

        while not resp_box and time.monotonic() < deadline:
            node.step()
            time.sleep(0.01)
        t.join(timeout=1.0)

        assert len(resp_box) == 1
        assert resp_box[0].success is True
        msgs = node.pubs['/rgbd_arm/targets'].messages
        assert len(msgs) == 1
        msg = msgs[0]
        assert msg.timestamp_ns == 12_000_000_000
        assert msg.header.stamp.sec == 12 and msg.header.stamp.nanosec == 0
        assert msg.left_top_valid is True and msg.right_top_valid is False
        assert msg.left_top_center.z == pytest.approx(1.05, abs=0.01)
        assert msg.left_top_center.x < 0.0
        assert msg.right_block_valid is True and msg.left_block_valid is False
        assert msg.right_block_state == 3  # 默认 top_split_red_left = 3
        assert msg.left_block_state == 0   # absent = 0
    finally:
        node.close()


def test_gui_keypress_triggers_capture_and_d435i_launch_args(monkeypatch, tmp_path):
    """验证 GUI 按 C 键触发 /rgbd_arm/capture 服务，以及 d435i_capture.launch 参数兼容。"""
    if importlib.util.find_spec('rclpy') is not None:
        pytest.skip('real rclpy installed; covered by ROS environment')
    _install_arm_ros_stubs(monkeypatch)
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.syspath_prepend(str(ROOT / 'ros2_ws/src/vision_depth'))
    importlib.invalidate_caches()

    from vision.types import Detection
    arm_mod = importlib.import_module('vision_depth.rgbd_arm_node')

    monkeypatch.setattr(
        arm_mod, 'checked_detector',
        lambda *args, **kwargs: (NS(detect=lambda img: [Detection((50, 40, 110, 100), 'top', 1, 0.9)]), {'stub': True}),
    )
    orig_declare = sys.modules['rclpy.node'].Node.declare_parameter

    def custom_declare(self, name, value):
        if name == 'output_dir':
            value = str(tmp_path / 'arm_gui')
        elif name == 'arm_config_file':
            value = str(ROOT / 'configs/arm_vision.yaml')
        elif name == 'burst_frames':
            value = 1
        orig_declare(self, name, value)

    monkeypatch.setattr(sys.modules['rclpy.node'].Node, 'declare_parameter', custom_declare)
    monkeypatch.setenv('DISPLAY', ':0')
    monkeypatch.setattr(arm_mod.cv2, 'namedWindow', lambda *a, **kw: None)
    monkeypatch.setattr(arm_mod.cv2, 'imshow', lambda *a, **kw: None)
    monkeypatch.setattr(arm_mod.cv2, 'getWindowProperty', lambda *a, **kw: 1)
    monkeypatch.setattr(arm_mod.cv2, 'destroyAllWindows', lambda: None)

    node_holder = []
    keys = iter([ord('c'), ord('q')])
    triggered_feed = {'done': False}

    def factory():
        node = arm_mod.RgbdArmNode()
        info, c_msg, d_msg = _make_d435i_overhead_frame(20)
        node.subs['/camera/color/camera_info'].cb(info)
        node.subs['/camera/aligned_depth_to_color/camera_info'].cb(info)
        node.subs['/camera/color/image_raw'].cb(c_msg)
        node.subs['/camera/aligned_depth_to_color/image_raw'].cb(d_msg)
        node_holder.append(node)
        return node

    def fake_wait_key(_delay):
        k = next(keys)
        if k == ord('q') and not triggered_feed['done']:
            # 在按下 c 后注入新帧让 Trigger 服务完成
            node = node_holder[0]
            for sec in (21, 22):
                _, cm, dm = _make_d435i_overhead_frame(sec)
                node.subs['/camera/color/image_raw'].cb(cm)
                node.subs['/camera/aligned_depth_to_color/image_raw'].cb(dm)
            deadline = time.monotonic() + 2.0
            while not node.pubs['/rgbd_arm/targets'].messages and time.monotonic() < deadline:
                node.step()
                time.sleep(0.01)
            triggered_feed['done'] = True
        return k

    monkeypatch.setattr(arm_mod.cv2, 'waitKey', fake_wait_key)
    rc = arm_mod.run_window(factory)
    assert rc == 0
    assert len(node_holder[0].pubs['/rgbd_arm/targets'].messages) == 1

    # 校对 d435i_capture.launch.py 对两种 realsense2_camera 参数命名版本的自适应解析
    launch_mod = ModuleType('launch')
    launch_actions = ModuleType('launch.actions')
    launch_cond = ModuleType('launch.conditions')
    launch_src = ModuleType('launch.launch_description_sources')
    launch_sub = ModuleType('launch.substitutions')
    launch_ros = ModuleType('launch_ros')
    launch_ros_actions = ModuleType('launch_ros.actions')
    ament_mod = ModuleType('ament_index_python')
    ament_pkg = ModuleType('ament_index_python.packages')
    launch_mod.LaunchDescription = lambda x: x
    launch_actions.DeclareLaunchArgument = lambda *a, **kw: None
    launch_actions.GroupAction = lambda **kw: None
    launch_actions.IncludeLaunchDescription = lambda *a, **kw: None
    launch_actions.LogInfo = lambda *a, **kw: None
    launch_actions.OpaqueFunction = lambda **kw: None
    launch_actions.SetEnvironmentVariable = lambda *a, **kw: None
    launch_cond.IfCondition = lambda *a, **kw: None
    launch_src.PythonLaunchDescriptionSource = lambda *a, **kw: None

    class FakeLaunchCfg:
        def __init__(self, key):
            self.key = key

        def perform(self, ctx):
            return ctx[self.key]

    launch_sub.LaunchConfiguration = FakeLaunchCfg
    launch_ros_actions.Node = lambda **kw: kw
    ament_pkg.get_package_share_directory = lambda _: str(ROOT / 'ros2_ws/src/vision_depth')
    for name, mod in (
        ('launch', launch_mod), ('launch.actions', launch_actions),
        ('launch.conditions', launch_cond),
        ('launch.launch_description_sources', launch_src), ('launch.substitutions', launch_sub),
        ('launch_ros', launch_ros), ('launch_ros.actions', launch_ros_actions),
        ('ament_index_python', ament_mod), ('ament_index_python.packages', ament_pkg),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    spec = importlib.util.spec_from_file_location(
        'd435i_launch_test', ROOT / 'ros2_ws/src/vision_depth/launch/d435i_capture.launch.py'
    )
    d435i_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(d435i_mod)

    args_new = d435i_mod._resolve_rs_launch_args(
        {'color_profile': '848x480x30', 'depth_profile': '848x480x30', 'camera_namespace': '/'},
        'camera_namespace rgb_camera.profile depth_module.profile pointcloud.enable',
    )
    assert args_new['rgb_camera.profile'] == '848x480x30'
    assert args_new['depth_module.profile'] == '848x480x30'
    assert args_new['camera_namespace'] == '/'

    args_old = d435i_mod._resolve_rs_launch_args(
        {'color_profile': '848x480x30', 'depth_profile': '848x480x30'},
        'rgb_camera.color_profile depth_module.depth_profile enable_pointcloud',
    )
    assert args_old['rgb_camera.color_profile'] == '848x480x30'
    assert args_old['depth_module.depth_profile'] == '848x480x30'
    assert 'camera_namespace' not in args_old

    arm_launch_spec = importlib.util.spec_from_file_location(
        'arm_launch_test', ROOT / 'ros2_ws/src/vision_depth/launch/rgbd_arm.launch.py'
    )
    arm_launch_mod = importlib.util.module_from_spec(arm_launch_spec)
    arm_launch_spec.loader.exec_module(arm_launch_mod)
    nodes = arm_launch_mod._arm_node({
        'config_file': '/tmp/arm.yaml',
        'weights': '',
        'arm_config_file': '',
        'headless': 'true',
        'start_continuous': 'false',
        'burst_frames': '7',
        'max_runtime_s': '',
    })
    assert nodes[0]['parameters'][1] == {'headless': True, 'start_continuous': False, 'burst_frames': 7}


def test_rgbd_arm_node_suppresses_nested_boxes_and_same_side_split(monkeypatch, tmp_path):
    """验证节点默认 conf=0.55，嵌套重框不分裂为双槽，且同侧双正 X 绝不强拆左右。"""
    if importlib.util.find_spec('rclpy') is not None:
        pytest.skip('real rclpy installed; covered by ROS environment')
    Trigger, _ = _install_arm_ros_stubs(monkeypatch)
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.syspath_prepend(str(ROOT / 'ros2_ws/src/vision_depth'))
    importlib.invalidate_caches()

    from vision.types import Detection
    arm_mod = importlib.import_module('vision_depth.rgbd_arm_node')

    class StubDetector:
        def detect(self, image):
            return [
                # 右侧嵌套重框（应被包含度抑制合并成 1 个，仅出 right_top）
                Detection((180, 40, 240, 100), 'block', 0, 0.85),
                Detection((186, 60, 234, 96), 'top', 1, 0.62),
                # 右侧另一个正 X 目标（同侧两个地面块只能留 1 个，left_block 必须 invalid）
                Detection((200, 130, 250, 180), 'top', 1, 0.90),
                Detection((255, 135, 298, 178), 'block', 0, 0.70),
            ]

    monkeypatch.setattr(
        arm_mod, 'checked_detector',
        lambda *args, **kwargs: (StubDetector(), {'stub': True}),
    )
    orig_declare = sys.modules['rclpy.node'].Node.declare_parameter

    def custom_declare(self, name, value):
        if name == 'output_dir':
            value = str(tmp_path / 'arm_out')
        elif name == 'arm_config_file':
            value = str(ROOT / 'configs/arm_vision.yaml')
        elif name == 'burst_frames':
            value = 1
        orig_declare(self, name, value)

    monkeypatch.setattr(sys.modules['rclpy.node'].Node, 'declare_parameter', custom_declare)

    node = arm_mod.RgbdArmNode()
    try:
        assert node.config['conf'] == pytest.approx(0.55)
        w, h = 320, 240
        color = np.full((h, w, 3), 120, dtype=np.uint8)
        depth = np.full((h, w), 1600, dtype=np.uint16)
        depth[40:100, 180:240] = 1050
        color[40:100, 180:240] = (0, 0, 220)
        depth[130:180, 200:250] = 1400
        color[130:180, 200:225] = (0, 0, 220)
        color[130:180, 225:250] = (220, 0, 0)
        depth[135:178, 255:298] = 1400
        color[135:178, 255:298] = (220, 0, 0)

        info, c0, d0 = _make_d435i_overhead_frame(19)
        node.subs['/camera/color/camera_info'].cb(info)
        node.subs['/camera/aligned_depth_to_color/camera_info'].cb(info)
        node.subs['/camera/color/image_raw'].cb(c0)
        node.subs['/camera/aligned_depth_to_color/image_raw'].cb(d0)

        c_msg = NS(
            width=w, height=h, step=w * 3, encoding='bgr8', is_bigendian=False,
            data=color.tobytes(),
            header=NS(frame_id='camera_color_optical_frame', stamp=NS(sec=20, nanosec=0)),
        )
        d_msg = NS(
            width=w, height=h, step=w * 2, encoding='16UC1', is_bigendian=False,
            data=depth.tobytes(),
            header=NS(frame_id='camera_color_optical_frame', stamp=NS(sec=20, nanosec=0)),
        )

        resp_box = []
        threading.Thread(
            target=lambda: resp_box.append(
                node.services['/rgbd_arm/capture'].cb(Trigger.Request(), Trigger.Response())
            ),
            daemon=True,
        ).start()
        deadline = time.monotonic() + 2.0
        while node._active_capture is None and time.monotonic() < deadline:
            time.sleep(0.005)
        node.subs['/camera/color/image_raw'].cb(c_msg)
        node.subs['/camera/aligned_depth_to_color/image_raw'].cb(d_msg)
        while not resp_box and time.monotonic() < deadline:
            node.step()
            time.sleep(0.01)

        msgs = node.pubs['/rgbd_arm/targets'].messages
        assert len(msgs) == 1
        msg = msgs[0]
        assert msg.timestamp_ns == 20_000_000_000
        assert msg.left_top_valid is False and msg.right_top_valid is True
        assert msg.left_block_valid is False and msg.right_block_valid is True
        assert msg.right_block_state == 3
    finally:
        node.close()

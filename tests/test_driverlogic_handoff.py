"""交接包、纯状态缓存、畸变兼容与只读入口的无硬件回归。"""
from dataclasses import FrozenInstanceError
import hashlib
import importlib
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'integration/driverlogic'))
sys.path.insert(0, str(ROOT/'ros2_ws/src/vision_depth'))
from MainLogic.adapters.rgbd import RgbdState
from lab.export_driverlogic import export_bundle
from vision.depth.rgbd import ColorRectifier
from vision_depth.color_config import load_color_config


def message(stamp=12_345_678_901, rows=None, frame='camera_color_optical_frame'):
    """生成与真实消息字段一致的样例。"""
    return NS(header=NS(stamp=NS(sec=stamp//10**9, nanosec=stamp % 10**9), frame_id=frame),
              candidates=[candidate()] if rows is None else rows)


def candidate(x=.12, z=.5):
    """构造正深度、法向朝相机的红色 block。"""
    result = NS(hypothesis=NS(class_id='block', score=.75),
                pose=NS(pose=NS(position=NS(x=x, y=-.02, z=z),
                                orientation=NS(x=1., y=0., z=0., w=0.))))
    return NS(class_id=0, color_id=1, detection=NS(results=[result]))


def test_snapshot_preserves_units_header_and_is_immutable():
    """输出保持米、采集时间和光学系，不与可变 ROS 输入共享对象。"""
    clock = [10.]
    state = RgbdState(clock=lambda: clock[0])
    assert state.snapshot().status == 'waiting'
    msg = message()
    state.update(msg)
    first = state.snapshot()
    assert first.stamp_ns == 12_345_678_901
    assert first.frame_id == 'camera_color_optical_frame'
    assert first.candidates[0].position_m == (.12, -.02, .5)
    assert first.candidates[0].normal == (0., 0., -1.)
    assert (first.candidates[0].class_id, first.candidates[0].color_id,
            first.candidates[0].class_name, first.candidates[0].score) == (0, 1, 'block', .75)
    with pytest.raises(FrozenInstanceError):
        first.candidates[0].color_id = 2
    msg.candidates[0].detection.results[0].pose.pose.position.x = 999.
    assert state.snapshot().candidates[0].position_m[0] == .12
    clock[0] = 10.5
    assert state.snapshot().status == 'active'
    clock[0] = 10.500001
    assert state.snapshot().status == 'stale'
    assert not state.snapshot().candidates
    assert first.candidates  # 历史快照不可变，每次决策需重新读。


def test_empty_same_stamp_restart_and_close():
    """同时间戳撤销也生效；接收重新开始可恢复，关闭后不能恢复旧目标。"""
    state = RgbdState()
    state.update(message())
    state.update(message(rows=[]))
    assert state.snapshot().status == 'empty'
    assert not state.snapshot().candidates
    state.update(message(stamp=1, rows=[candidate(.3), candidate(.7)]))
    assert [v.position_m[0] for v in state.snapshot().candidates] == [.3, .7]
    state.clear('disabled')
    assert state.snapshot().status == 'disabled'
    assert not state.snapshot().candidates
    state.clear('waiting')
    assert state.snapshot().status == 'waiting'
    state.close()
    state.clear('waiting')
    state.close()
    state.update(message())
    assert state.snapshot().status == 'closed'
    assert not state.snapshot().candidates


@pytest.mark.parametrize('field,value', [('z', 0.), ('z', float('nan'))])
def test_invalid_candidate_cannot_retain_previous_target(field, value):
    """非法深度使本帧无效，不能沿用上一帧。"""
    state = RgbdState()
    state.update(message())
    row = candidate()
    setattr(row.detection.results[0].pose.pose.position, field, value)
    assert state.update(message(rows=[row])) == 1
    assert state.invalid_candidates == 1
    assert not state.snapshot().candidates
    assert state.snapshot().status == 'invalid'


def test_bad_rows_do_not_suppress_good_rows_and_header_failure_clears():
    """缺失 results 和退化四元数只跳过对应项，损坏 header 撤销整帧。"""
    state = RgbdState()
    bad = candidate()
    bad.detection.results[0].pose.pose.orientation.x = 0.
    state.update(message(rows=[NS(detection=NS(results=[])), bad, candidate()]))
    assert len(state.snapshot().candidates) == 1
    assert state.invalid_candidates == 2
    state.update(message(frame=''))
    assert state.snapshot().status == 'invalid'
    assert not state.snapshot().candidates


@pytest.mark.parametrize('age', [0., -1., float('inf'), float('nan')])
def test_bad_timeout_is_rejected(age):
    """无效超时不能悄悄禁用断流保护。"""
    with pytest.raises(ValueError, match='max_age_s'):
        RgbdState(age)


def test_concurrent_readers_never_observe_mixed_frames():
    """ROS 与业务线程并行时，时间戳和位置来自同一次整帧更新。"""
    state = RgbdState(max_age_s=60)
    barrier = threading.Barrier(2)
    errors = []

    def writer():
        """连续写入可按 stamp 核对的帧。"""
        barrier.wait()
        for value in range(1, 501):
            state.update(message(stamp=value, rows=[candidate(float(value))]))
            if value % 20 == 0:
                time.sleep(0)

    worker = threading.Thread(target=writer)
    worker.start()
    barrier.wait()
    for _ in range(1000):
        snapshot = state.snapshot()
        if snapshot.candidates and snapshot.candidates[0].position_m[0] != snapshot.stamp_ns:
            errors.append(snapshot)
        time.sleep(0)
    worker.join(timeout=5)
    assert not worker.is_alive()
    assert not errors


def test_export_complete_hashed_and_models_separate(tmp_path):
    """交付包含 vision_lib 布局与校验和，模型与源码分开，无缓存和离线工具。"""
    model_dir = tmp_path/'models'
    model_dir.mkdir()
    (model_dir/'yolov8n_v9clean.onnx').write_bytes(b'test asset, not a runnable model')
    (model_dir/'yolov8n_v9clean.names.json').write_text('{"0":"block","1":"top"}')
    out = export_bundle(tmp_path/'handoff', model_dir)
    manifest = json.loads((out/'MANIFEST.json').read_text(encoding='utf-8'))
    assert manifest['driverlogic_branch'] == 'driverLogic_2027'
    for row in manifest['files']:
        path = out/row['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256']
        assert not any(p in path.relative_to(out).parts for p in ('__pycache__', 'lab', 'bags', 'output'))
    for relative in ('vision_lib/vision/config/loader.py', 'vision_lib/vision/aruco/pose.py',
                     'vision_lib/vision_depth/vision_depth/launch_transport.py',
                     'vision_lib/vision_depth/vision_depth/color_config.py',
                     'vision_lib/vision_interfaces/CMakeLists.txt',
                     'vision_lib/vision_depth/resource/vision_depth',
                     'vision_lib/pyproject.toml', 'vision_lib/requirements.txt',
                     'configs/color_thresholds.yaml', 'models/SHA256SUMS',
                     'COLCON_IGNORE', 'mainlogic/MainLogic/MAIN/rgbd_readonly.py'):
        assert (out/relative).is_file(), relative
    assert not (out/'vision_lib/vision_depth/config/fastdds_shm_only.xml').exists()
    assert not (out/'vision_lib/vision_depth/launch/camera_only.launch.py').exists()
    viewer_yaml = (out/'vision_lib/vision_depth/config/rgbd_side_viewer.yaml').read_text(encoding='utf-8')
    assert 'models/yolov8n_v9clean.onnx' in viewer_yaml
    assert 'knowledge/models/' not in viewer_yaml
    assert 'start_enabled: false' in viewer_yaml
    package_xml = (out/'vision_lib/vision_depth/package.xml').read_text(encoding='utf-8')
    assert '<exec_depend>std_srvs</exec_depend>' in package_xml
    assert len(list((out/'model_assets').iterdir())) == 2
    assert not list((out/'vision_lib').rglob('*.onnx'))
    before = (out/'MANIFEST.json').read_bytes()
    with pytest.raises(FileExistsError):
        export_bundle(out)
    assert (out/'MANIFEST.json').read_bytes() == before


def test_export_missing_or_mismatched_assets_leaves_no_output(tmp_path):
    """缺少或类别不配套的模型必须在输出前失败。"""
    model_dir = tmp_path/'models'
    model_dir.mkdir()
    with pytest.raises(ValueError, match='model asset'):
        export_bundle(tmp_path/'missing', model_dir)
    (model_dir/'yolov8n_v9clean.onnx').write_bytes(b'test')
    (model_dir/'yolov8n_v9clean.names.json').write_text('["other"]')
    with pytest.raises(ValueError, match='names must be 0=block'):
        export_bundle(tmp_path/'wrong', model_dir)
    assert not (tmp_path/'missing').exists()
    assert not (tmp_path/'wrong').exists()


def test_readonly_module_import_has_no_hardware_or_ros_initialization():
    """只读入口可直接导入且不加载串口/底盘模块。"""
    before = set(sys.modules)
    module = importlib.import_module('MainLogic.MAIN.rgbd_readonly')
    assert callable(module.async_main)
    added = set(sys.modules)-before
    assert not any('serial_node' in name or name.endswith('.Move') for name in added)


def test_export_rejects_recursion_into_source():
    """输出位于源树内部时拒绝，避免边复制边递归增长。"""
    with pytest.raises(ValueError, match='copied source tree'):
        export_bundle(ROOT/'vision/this-directory-must-not-be-created')
    assert not (ROOT/'vision/this-directory-must-not-be-created').exists()


def test_export_failure_cleans_only_its_new_directory(tmp_path, monkeypatch):
    """复制中途失败不留下半包，也不触碰既有目录。"""
    import lab.export_driverlogic as exporter
    preserved = tmp_path/'preserved'
    preserved.mkdir()
    (preserved/'note').write_text('keep')

    def fail_copy(source, target):
        """模拟中途的磁盘写入错误。"""
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('partial')
        raise OSError('test disk failure')

    monkeypatch.setattr(exporter, '_copy', fail_copy)
    with pytest.raises(OSError, match='disk failure'):
        exporter.export_bundle(tmp_path/'failed')
    assert not (tmp_path/'failed').exists()
    assert (preserved/'note').read_text() == 'keep'


def test_color_rectifier_supports_rational_polynomial_and_validates_length():
    """支持 rational_polynomial 及 9 维末尾零项，非法长度直接拒绝。"""
    color = np.full((60, 80, 3), 120, dtype=np.uint8)
    base_info = {'width': 80, 'height': 60, 'frame_id': 'optical',
                 'k': [100., 0., 40., 0., 100., 30., 0., 0., 1.], 'd': [0.]*5}
    rectifier = ColorRectifier()
    for d in ([0.]*8, [0.]*8 + [0.]):
        ci = dict(base_info, distortion_model='rational_polynomial', d=d)
        rectified, valid = rectifier.apply(color, ci, base_info)
        assert rectified.shape == color.shape
        assert valid.all()
    with pytest.raises(ValueError, match='distortion length'):
        rectifier.apply(color, dict(base_info, distortion_model='rational_polynomial', d=[0.]*7), base_info)
    with pytest.raises(ValueError, match='distortion length'):
        rectifier.apply(color, dict(base_info, distortion_model='rational_polynomial', d=[0.]*8 + [0.1]), base_info)


def test_load_color_config_reads_repo_thresholds():
    """vision_depth 独立配置读取器可校验并解析仓库判色阈值。"""
    thresholds, cfg = load_color_config(ROOT/'configs/color_thresholds.yaml')
    assert 'red' in thresholds and 'blue' in thresholds
    assert cfg.min_valid_pixels >= 1
    assert 0.0 < cfg.hit_ratio_min <= 1.0


def test_adapter_enable_disable_flow_without_ros(monkeypatch):
    """无 ROS 环境下通过桩对象验证 RgbdAdapter 异步开关、迟到帧拦截与关闭清理。"""
    import asyncio
    from types import ModuleType
    from MainLogic.adapters.rgbd import RgbdAdapter

    rclpy_mod = ModuleType('rclpy')
    qos_mod = ModuleType('rclpy.qos')
    qos_mod.DurabilityPolicy = NS(VOLATILE=0)
    qos_mod.HistoryPolicy = NS(KEEP_LAST=0)
    qos_mod.ReliabilityPolicy = NS(RELIABLE=0)
    qos_mod.QoSProfile = lambda **kwargs: NS(**kwargs)
    std_srvs_mod = ModuleType('std_srvs')
    std_srvs_srv = ModuleType('std_srvs.srv')
    std_srvs_srv.SetBool = NS(Request=lambda: NS(data=False))
    vision_if_mod = ModuleType('vision_interfaces')
    vision_if_msg = ModuleType('vision_interfaces.msg')
    vision_if_msg.RgbdCandidateArray = object
    for name, mod in (('rclpy', rclpy_mod), ('rclpy.qos', qos_mod),
                      ('std_srvs', std_srvs_mod), ('std_srvs.srv', std_srvs_srv),
                      ('vision_interfaces', vision_if_mod), ('vision_interfaces.msg', vision_if_msg)):
        monkeypatch.setitem(sys.modules, name, mod)

    class FakeFuture:
        """立即完成的假 future。"""
        def __init__(self, response):
            self._response = response

        def done(self):
            return True

        def cancel(self):
            pass

        def result(self):
            return self._response

    class FakeClient:
        """记录开关请求并返回配置结果。"""
        def __init__(self):
            self.requests = []
            self.ready = True

        def service_is_ready(self):
            return self.ready

        def call_async(self, request):
            self.requests.append(request.data)
            return FakeFuture(NS(success=True, message='ok'))

    class FakeNode:
        """最小节点桩，提供订阅、客户端与日志接口。"""
        def __init__(self):
            self.client = FakeClient()
            self.sub_callback = None
            self.destroyed = []
            self.logger = NS(info=lambda *a: None, warning=lambda *a: None, error=lambda *a: None)

        def create_client(self, srv_type, name):
            return self.client

        def create_subscription(self, msg_type, topic, cb, qos):
            self.sub_callback = cb
            return ('sub', topic)

        def destroy_subscription(self, sub):
            self.destroyed.append(sub)

        def destroy_client(self, client):
            self.destroyed.append('client')

        def get_logger(self):
            return self.logger

    node = FakeNode()
    adapter = RgbdAdapter(node)

    async def exercise():
        assert adapter.enabled is None
        assert adapter.snapshot().status == 'waiting'
        assert await adapter.enable() is True
        assert adapter.enabled is True
        node.sub_callback(message())
        assert adapter.snapshot().status == 'active'
        assert len(adapter.snapshot().candidates) == 1

        assert await adapter.disable() is True
        assert adapter.enabled is False
        assert adapter.snapshot().status == 'disabled'
        assert adapter.snapshot().candidates == ()

        # 关闭后收到的迟到帧必须被丢弃，不能恢复旧候选。
        node.sub_callback(message())
        assert adapter.snapshot().status == 'disabled'

        # 再次开启应进入 waiting，不能沿用关闭前的旧数据。
        assert await adapter.enable() is True
        assert adapter.snapshot().status == 'waiting'
        assert node.client.requests == [True, False, True]

    asyncio.run(exercise())
    adapter.close()
    assert adapter.snapshot().status == 'closed'
    assert len(node.destroyed) == 2

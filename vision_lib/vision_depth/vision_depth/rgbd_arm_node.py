"""俯视机械臂视觉 ROS 2 节点：相机常开待机、Trigger 命令多帧拍照、按键触发与话题发布。

用大白话说
    启动后相机一直保持开启并同步采集，但默认待机不乱发数据。
    机械臂底盘停稳后调用 /rgbd_arm/capture（std_srvs/srv/Trigger），或在调试窗口按
    Space / C 键触发，节点清空旧帧并采集连续多帧做中值滤波和上表面拟合，然后向外
    发布一次 /rgbd_arm/targets。按 P 键或调用 /rgbd_arm/set_continuous 可切换连续预览。
"""

from collections import deque
import os
from pathlib import Path
import threading
import time
import uuid

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_srvs.srv import SetBool, Trigger

from vision.depth import Intrinsics

from .arm_pipeline import (
    ArmPipeline,
    checked_detector,
    info_dict,
    load_arm_config,
    render_arm_result,
    save_arm_snapshot,
)
from .arm_publish import ArmTargetsPublisher
from .ground_calibrate import (
    calibrate_ground_from_frame,
    resolve_safe_sync_target,
    update_arm_vision_yaml,
)
from .sensor_qos import sensor_qos
from .side_sync import LatestWorker, RgbdSynchronizer


def _reentrant_group():
    """真实 ROS 环境使用 ReentrantCallbackGroup 避免 Trigger 等待时阻塞图像接收。"""
    try:
        from rclpy.callback_groups import ReentrantCallbackGroup
        return ReentrantCallbackGroup()
    except ImportError:
        return None


class RgbdArmNode(Node):
    """Gemini 336L 俯视识别节点：支持单次高精拍照触发与连续预览切换。"""

    def __init__(self):
        super().__init__('rgbd_arm_node')
        defaults = {
            'color_topic': '/camera/color/image_raw',
            'depth_topic': '/camera/depth/image_raw',
            'color_info_topic': '/camera/color/camera_info',
            'depth_info_topic': '/camera/depth/camera_info',
            'output_topic': '/rgbd_arm/targets',
            'marker_topic': '/rgbd_arm/markers',
            'weights': 'models/yolov8n_arm_top_obb.onnx',
            'model_type': 'obb',
            'imgsz': 640,
            'conf': 0.55,
            'iou': 0.45,
            'max_detections': 32,
            'target_classes': [-1],
            'class_names': [''],
            'arm_config_file': 'configs/arm_vision.yaml',
            'sync_tolerance_ms': 15.0,
            'sync_wait_ms': 60.0,
            'queue_capacity': 12,
            'burst_frames': 5,
            'capture_timeout_s': 3.0,
            'start_continuous': False,
            'headless': False,
            'output_dir': 'output/arm_vision',
            'max_runtime_s': 0.0,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.config = {name: self.get_parameter(name).value for name in defaults}
        c = self.config
        if (
            not np.isfinite(c['sync_tolerance_ms']) or c['sync_tolerance_ms'] <= 0
            or not np.isfinite(c['sync_wait_ms']) or c['sync_wait_ms'] <= 0
            or not np.isfinite(c['capture_timeout_s']) or c['capture_timeout_s'] <= 0
            or int(c['burst_frames']) < 1
        ):
            raise ValueError('invalid timing or burst parameters')

        mapping, overhead_params, thresholds, color_cfg, layout_cfg = load_arm_config(c['arm_config_file'])
        weights_str = str(c['weights']).strip()
        if overhead_params.proposal_mode == 'depth_only' and not weights_str:
            detector = None
            self.model = {'proposal_mode': 'depth_only', 'weights': None}
        else:
            classes = list(c['target_classes'])
            if classes == [-1]:
                classes = []
            names = list(c['class_names'])
            if names == ['']:
                names = []
            detector, self.model = checked_detector(
                weights_str, c['imgsz'], c['conf'], c['iou'], classes, names,
                c['max_detections'], model_type=c.get('model_type', 'detect'),
            )
        self.arm_config = {
            'file': str(Path(c['arm_config_file']).expanduser().resolve()),
            'mapping': mapping,
            'layout_cfg': layout_cfg,
        }
        self.pipeline = ArmPipeline(
            detector,
            params=overhead_params,
            thresholds=thresholds,
            color_cfg=color_cfg,
            ground_state_mapping=mapping,
            layout_cfg=layout_cfg,
        )
        self.worker = LatestWorker(self.pipeline)
        self.sync = RgbdSynchronizer(
            round(c['sync_tolerance_ms'] * 1e6),
            c['sync_wait_ms'] / 1000.0,
            int(c['queue_capacity']),
        )
        self._lock = threading.RLock()
        self.infos = {}
        self.stream_ok = {'color': False, 'depth': False}
        self.problems = {}
        self.arrivals = {'color': deque(maxlen=120), 'depth': deque(maxlen=120)}
        self.continuous = bool(c['start_continuous'])
        self.last_result = None

        self._burst_frames = int(c['burst_frames'])
        self._capture_seq = 0
        self._active_capture = None  # dict: id, target_count, pairs, event, done, success, message
        self._submitted_capture_id = None

        self.publisher = ArmTargetsPublisher(self, c['output_topic'], c['marker_topic'])
        self.started = time.monotonic()
        self.run_dir = Path(c['output_dir']).expanduser() / (
            'run_' + time.strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:8]
        )
        self.run_dir.mkdir(parents=True, exist_ok=False)

        cb_group = _reentrant_group()
        sub_kwargs = {'callback_group': cb_group} if cb_group is not None else {}
        srv_kwargs = {'callback_group': cb_group} if cb_group is not None else {}

        self.subscriptions_ = []
        for role in ('color', 'depth'):
            self.subscriptions_.append(
                self.create_subscription(
                    Image, c[f'{role}_topic'], self._image_callback(role), sensor_qos(5), **sub_kwargs
                )
            )
            self.subscriptions_.append(
                self.create_subscription(
                    CameraInfo, c[f'{role}_info_topic'], self._info_callback(role), sensor_qos(5), **sub_kwargs
                )
            )

        self.capture_service = self.create_service(
            Trigger, '/rgbd_arm/capture', self._handle_capture, **srv_kwargs
        )
        self.continuous_service = self.create_service(
            SetBool, '/rgbd_arm/set_continuous', self._handle_set_continuous, **srv_kwargs
        )
        self.get_logger().info(
            f'rgbd_arm_node ready: topic={c["output_topic"]}, '
            f'trigger=/rgbd_arm/capture, burst_frames={self._burst_frames}'
        )

    def start_capture(self) -> dict:
        """开启一次新的多帧采集请求，清空历史队列确保只用触发后的新图像。"""
        with self._lock:
            prev = self._active_capture
            if prev is not None and not prev['done']:
                prev['done'] = True
                prev['success'] = False
                prev['message'] = 'superseded by newer capture request'
                prev['event'].set()
            self._capture_seq += 1
            cid = self._capture_seq
            self.sync.reset()
            self.worker.invalidate()
            req = {
                'id': cid,
                'target_count': self._burst_frames,
                'pairs': [],
                'event': threading.Event(),
                'done': False,
                'success': False,
                'message': 'pending',
                'started': time.monotonic(),
            }
            self._active_capture = req
            self._submitted_capture_id = None
            return req

    def _finish_capture(self, capture_id: int, success: bool, message: str) -> None:
        with self._lock:
            req = self._active_capture
            if req is not None and req['id'] == capture_id and not req['done']:
                req['done'] = True
                req['success'] = bool(success)
                req['message'] = str(message)
                req['event'].set()

    def _handle_capture(self, request, response):
        """ROS 2 Trigger 服务回调：等待一次完整触发拍照+发布结束后返回结果摘要。"""
        del request
        with self._lock:
            if not all(self.stream_ok.values()) or len(self.infos) < 2:
                detail = '; '.join(self.problems.values()) or 'camera streams or CameraInfo not ready'
                response.success = False
                response.message = f'camera not ready: {detail}'
                return response
        req = self.start_capture()
        timeout_s = float(self.config['capture_timeout_s'])
        if not req['event'].wait(timeout=timeout_s):
            self._finish_capture(req['id'], False, f'capture timed out after {timeout_s:.1f}s')
        response.success = bool(req['success'])
        response.message = str(req['message'])
        return response

    def set_continuous(self, enabled: bool) -> tuple[bool, str]:
        """切换连续调试模式。"""
        with self._lock:
            self.continuous = bool(enabled)
            self.sync.reset()
            self.worker.invalidate()
            self._submitted_capture_id = None
        msg = 'continuous enabled' if self.continuous else 'standby (trigger mode)'
        self.get_logger().info(f'/rgbd_arm/set_continuous -> {msg}')
        return True, msg

    def _handle_set_continuous(self, request, response):
        response.success, response.message = self.set_continuous(request.data)
        return response

    def _image_callback(self, role):
        def callback(msg):
            now = time.monotonic()
            with self._lock:
                self.arrivals[role].append(now)
                info = self.infos.get(role)
                okay = bool(
                    info
                    and msg.header.frame_id == info['frame_id']
                    and (msg.width, msg.height) == (info['width'], info['height'])
                )
                self.stream_ok[role] = okay
                if not okay:
                    self.problems[role] = f'{role}: WAIT_INFO or geometry mismatch'
                    self.sync.reset()
                    return
                self.problems.pop(role, None)
                active_cap = self._active_capture
                need_frames = self.continuous or (
                    active_cap is not None and not active_cap['done']
                    and len(active_cap['pairs']) < active_cap['target_count']
                )
                if not need_frames:
                    return
                stamp = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
                self.sync.add(role, stamp, now, msg)
        return callback

    def _info_callback(self, role):
        def callback(msg):
            try:
                info = info_dict(msg)
            except ValueError as exc:
                with self._lock:
                    self.problems[f'{role}_info'] = str(exc)
                    self.infos.pop(role, None)
                    self.stream_ok = {'color': False, 'depth': False}
                    self.sync.reset()
                return
            with self._lock:
                self.problems.pop(f'{role}_info', None)
                if self.infos.get(role) != info:
                    self.infos[role] = info
                    self.stream_ok = {'color': False, 'depth': False}
                    self.sync.reset()
        return callback

    def stats(self, now: float) -> dict:
        counts, _ = self.worker.stats()
        result = dict(counts)
        with self._lock:
            for role, arrival in self.arrivals.items():
                recent = [v for v in arrival if now - v <= 2.0]
                result[f'{role}_fps'] = (
                    (len(recent) - 1) / (recent[-1] - recent[0])
                    if len(recent) > 1 and now - recent[-1] < 0.5
                    else 0.0
                )
        return result

    def step(self) -> tuple[dict | None, str, bool]:
        """推进配对采集、后台计算与话题发布，返回 (最新结果, 状态文本, 是否正在采集)。"""
        now = time.monotonic()
        with self._lock:
            ready_streams = all(self.stream_ok.values()) and len(self.infos) == 2
            pairs = self.sync.poll(now) if ready_streams else []
            req = self._active_capture
            capturing = bool(req is not None and not req['done'])

            if capturing:
                if pairs and self._submitted_capture_id != req['id']:
                    need = req['target_count'] - len(req['pairs'])
                    if need > 0:
                        req['pairs'].extend(pairs[:need])
                    if len(req['pairs']) >= req['target_count']:
                        self._submitted_capture_id = req['id']
                        self.worker.submit({
                            'pairs': list(req['pairs']),
                            'ci': self.infos['color'],
                            'di': self.infos['depth'],
                            'capture_id': req['id'],
                            'trigger_mode': 'trigger',
                        })
            elif self.continuous and pairs:
                self.worker.submit({
                    'pairs': [pairs[-1]],
                    'ci': self.infos['color'],
                    'di': self.infos['depth'],
                    'capture_id': 0,
                    'trigger_mode': 'continuous',
                })

            problem_text = '; '.join(self.problems.values()) or (
                'CAPTURING...' if capturing else ('READY (STANDBY)' if ready_streams else 'WAIT_CAMERA_STREAM')
            )

        ready = self.worker.take()
        if ready is not None:
            cid = int(ready['job'].get('capture_id', 0))
            if ready['error']:
                self.get_logger().error(f'arm pipeline error: {ready["error"]}')
                if cid > 0:
                    self._finish_capture(cid, False, ready['error'])
            else:
                value = ready['value']
                summary = self.publisher.publish(value)
                self.last_result = value
                self.get_logger().info(f'published [{value["trigger_mode"]}]: {summary}')
                if cid > 0:
                    self._finish_capture(cid, True, summary)

        return self.last_result, problem_text, capturing

    def calibrate_and_sync_yaml(self, result: dict, shown: np.ndarray) -> tuple[bool, str]:
        """一键按当前快照标定工作桌面/地面平面、校验后同步写入 YAML 并立即热加载生效。"""
        saved = save_arm_snapshot(
            self.run_dir / 'snapshots',
            result,
            shown,
            {'model': self.model, 'config': self.config, 'arm_config': self.arm_config},
        )
        intr_dict = result.get('intrinsics')
        depth = result['depth']
        if isinstance(intr_dict, dict):
            intr = Intrinsics(
                fx=float(intr_dict['fx']),
                fy=float(intr_dict['fy']),
                cx=float(intr_dict['cx']),
                cy=float(intr_dict['cy']),
                width=int(intr_dict.get('width', depth.shape[1])),
                height=int(intr_dict.get('height', depth.shape[0])),
            )
        else:
            raise ValueError('current frame missing rectified intrinsics')

        calib = calibrate_ground_from_frame(
            depth,
            intr,
            objects=result.get('objects') or (),
            base_params=self.pipeline.params,
            valid_mask=result.get('valid_mask'),
        )
        if not calib.get('ok'):
            reason = str(calib.get('reason', 'unknown calibration error'))
            self.get_logger().warning(f'ground calibration rejected (snapshot={saved}): {reason}')
            return False, f'CALIB REJECTED: {reason}'

        src_yaml = Path(self.arm_config['file'])
        dst_yaml = resolve_safe_sync_target(src_yaml)
        update_arm_vision_yaml(
            src_yaml,
            calib,
            output_yaml=dst_yaml,
            validator=load_arm_config,
        )
        _, new_params, _, _, _ = load_arm_config(dst_yaml)
        self.pipeline.update_params(new_params)
        self.arm_config['file'] = str(dst_yaml.resolve())

        obj_summary = ', '.join(
            f"#{o['index']}:h={o['h_gnd_mm']:.0f}mm/t={o['tilt_deg']:.1f}d"
            for o in calib.get('verified_objects') or ()
            if o.get('status') == 'ok' and o.get('h_gnd_mm') is not None
        ) or 'no_objects'
        self.get_logger().info(
            f'ground calibrated & synced -> {dst_yaml} (snapshot={saved}): '
            f'd={calib["d_mm"]:.1f}mm, Z={calib["nominal_ground_z_m"]:.4f}m, '
            f'tilt={calib["camera_tilt_deg"]:.2f}deg, inlier={calib["inlier_ratio"] * 100:.1f}%, '
            f'band={calib["ground_band_mm"]:.0f}mm, verified=[{obj_summary}]'
        )
        banner = (
            f'CALIB OK -> {dst_yaml.name} | '
            f'd={calib["d_mm"]:.0f}mm Z={calib["nominal_ground_z_m"]:.4f}m '
            f'tilt={calib["camera_tilt_deg"]:.1f}d inlier={calib["inlier_ratio"] * 100:.0f}% '
            f'({obj_summary})'
        )
        return True, banner

    def close(self) -> None:
        self.worker.close()


def _spin_executor(executor, stop_event: threading.Event):
    while not stop_event.is_set() and rclpy.ok():
        try:
            executor.spin_once(timeout_sec=0.01)
        except Exception:
            break


def run_window(node_factory, args=None) -> int:
    """主线程运行调试窗口与状态推进，后台 MultiThreadedExecutor 并发处理图像与 Trigger 服务。"""
    rclpy.init(args=args)
    node = None
    executor = None
    spin_thread = None
    stop_event = threading.Event()
    capture_client = None
    continuous_client = None
    pending_capture = None
    pending_continuous = None
    overlay = True
    depth_visible = True
    show_fit = True
    shown = None
    last_result_ref = None
    last_render_state = None
    last_render_at = 0.0
    notice_msg = None
    notice_color = (80, 230, 120)
    notice_until = 0.0

    try:
        node = node_factory()
        headless = bool(node.config['headless'])
        if not headless:
            if not os.environ.get('DISPLAY') and not os.environ.get('WAYLAND_DISPLAY'):
                raise ValueError('GUI display unavailable; run with headless:=true')
            capture_client = node.create_client(Trigger, '/rgbd_arm/capture')
            continuous_client = node.create_client(SetBool, '/rgbd_arm/set_continuous')
            cv2.namedWindow('Gemini 336L Arm Vision', cv2.WINDOW_NORMAL)

        # 若处于真实 ROS 环境，使用 MultiThreadedExecutor 后台线程接收双流及并发响应 Trigger。
        if hasattr(rclpy, 'executors') and hasattr(rclpy.executors, 'MultiThreadedExecutor'):
            executor = rclpy.executors.MultiThreadedExecutor(num_threads=2)
            executor.add_node(node)
            spin_thread = threading.Thread(target=_spin_executor, args=(executor, stop_event), daemon=True)
            spin_thread.start()

        while rclpy.ok():
            if spin_thread is None:
                rclpy.spin_once(node, timeout_sec=0.005)

            if pending_capture is not None and pending_capture.done():
                try:
                    resp = pending_capture.result()
                    if resp is not None and not resp.success:
                        node.get_logger().warning(f'capture rejected: {resp.message}')
                except Exception as exc:
                    node.get_logger().warning(f'capture call failed: {exc!r}')
                pending_capture = None

            if pending_continuous is not None and pending_continuous.done():
                pending_continuous = None

            result, problem, capturing = node.step()
            now = time.monotonic()

            if not headless:
                active_notice = (notice_msg, notice_color) if (notice_msg and now < notice_until) else None
                render_state = (
                    overlay, depth_visible, show_fit,
                    node.continuous, capturing, None if result is not None else problem,
                    active_notice[0] if active_notice else None,
                )
                # 仅在帧更新、状态/显示开关变化或低频 FPS 栏刷新时重绘，避免空转重绘抢占 GIL。
                need_redraw = (
                    shown is None
                    or result is not last_result_ref
                    or render_state != last_render_state
                    or (now - last_render_at) >= 0.25
                )
                if need_redraw:
                    if result is None:
                        shown = np.zeros((480, 960, 3), np.uint8)
                        cv2.putText(shown, problem[:100], (20, 60),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2)
                        cv2.putText(shown, 'Space/C: cap | P: cont | D: dep | M: mask | G: fit | S: snap | B: calib | Q: quit',
                                    (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1)
                    else:
                        shown = render_arm_result(
                            result, node.stats(now), overlay=overlay,
                            depth_visible=depth_visible, continuous=node.continuous,
                            capturing=capturing, show_fit=show_fit,
                            notice=active_notice,
                        )
                    cv2.imshow('Gemini 336L Arm Vision', shown)
                    last_result_ref = result
                    last_render_state = render_state
                    last_render_at = now
                key = cv2.waitKey(10) & 255
                if cv2.getWindowProperty('Gemini 336L Arm Vision', cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key in (ord('q'), 27):
                    break
                if key in (ord(' '), ord('c'), ord('C')) and pending_capture is None and capture_client is not None:
                    if capture_client.service_is_ready():
                        pending_capture = capture_client.call_async(Trigger.Request())
                    else:
                        node.get_logger().warning('/rgbd_arm/capture service not ready')
                if key in (ord('p'), ord('P')) and pending_continuous is None and continuous_client is not None:
                    if continuous_client.service_is_ready():
                        req = SetBool.Request()
                        req.data = not node.continuous
                        pending_continuous = continuous_client.call_async(req)
                if key in (ord('m'), ord('M')):
                    overlay = not overlay
                if key in (ord('d'), ord('D')):
                    depth_visible = not depth_visible
                if key in (ord('g'), ord('G')):
                    show_fit = not show_fit
                if key in (ord('s'), ord('S')) and result is not None:
                    try:
                        saved = save_arm_snapshot(
                            node.run_dir / 'snapshots', result, shown,
                            {'model': node.model, 'config': node.config, 'arm_config': node.arm_config},
                        )
                        node.get_logger().info(f'snapshot saved: {saved}')
                        notice_msg = f'SNAPSHOT SAVED: {saved.name}'
                        notice_color = (220, 220, 90)
                        notice_until = time.monotonic() + 3.0
                    except (OSError, cv2.error) as exc:
                        node.get_logger().error(f'snapshot failed: {exc}')
                if key in (ord('b'), ord('B')) and result is not None:
                    try:
                        ok_cal, msg_cal = node.calibrate_and_sync_yaml(result, shown)
                        notice_msg = msg_cal
                        notice_color = (80, 230, 120) if ok_cal else (80, 120, 255)
                        notice_until = time.monotonic() + 6.0
                    except Exception as exc:
                        node.get_logger().error(f'ground calibration failed: {exc}')
                        notice_msg = f'CALIB ERROR: {exc}'
                        notice_color = (80, 120, 255)
                        notice_until = time.monotonic() + 6.0
            else:
                time.sleep(0.005)

            if node.config['max_runtime_s'] and now - node.started >= float(node.config['max_runtime_s']):
                break
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print(f'rgbd_arm_node error: {type(exc).__name__}: {exc}')
        return 2
    finally:
        stop_event.set()
        if spin_thread is not None:
            spin_thread.join(timeout=1.0)
        if executor is not None:
            executor.shutdown()
        if capture_client is not None and node is not None:
            node.destroy_client(capture_client)
        if continuous_client is not None and node is not None:
            node.destroy_client(continuous_client)
        if node is not None:
            node.close()
            node.destroy_node()
        cv2.destroyAllWindows()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


def main(args=None) -> int:
    """启动俯视机械臂视觉节点。"""
    return run_window(RgbdArmNode, args)


if __name__ == '__main__':
    raise SystemExit(main())

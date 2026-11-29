"""RGB-D 候选只读适配与视觉开关客户端。

视觉节点负责相机、YOLO、深度和平面拟合，主逻辑只消费它发布的最新候选：
``/rgbd_side/candidates``，类型 ``vision_interfaces/msg/RgbdCandidateArray``

这里不初始化 ROS、不创建 executor、不做 TF 和抓取决策。ROS 回调只更新
线程安全缓存；业务协程通过 :meth:`RgbdAdapter.snapshot` 读取不可变快照，
通过 :meth:`RgbdAdapter.enable` / :meth:`RgbdAdapter.disable` 控制视觉计算。
候选超过 ``max_age_s`` 后自动清空，避免业务读到过期的可见面位置。
"""

from dataclasses import dataclass
import asyncio
import math
import threading
import time

# 与 vision_depth 的发布话题、QoS 和本地有效期保持一致
DEFAULT_TOPIC = '/rgbd_side/candidates'
DEFAULT_MAX_AGE_S = 0.5
DEFAULT_CONTROL_SERVICE = '/rgbd_side/set_enabled'
DEFAULT_SERVICE_TIMEOUT_S = 2.0


@dataclass(frozen=True)
class RgbdCandidate:
    """单个可见面候选；位置单位米，法向为相机光学系单位向量。"""

    class_id: int
    color_id: int
    class_name: str
    score: float
    position_m: tuple[float, float, float]
    normal: tuple[float, float, float]


@dataclass(frozen=True)
class RgbdSnapshot:
    """只读整帧快照；stamp_ns 为采集时间，age_s 仅为本地接收后年龄

    status 为 waiting / active / empty / stale / invalid / disabled / closed
    只有 active 有候选；其余状态的 candidates 均为空元组
    """

    stamp_ns: int
    frame_id: str
    candidates: tuple[RgbdCandidate, ...]
    age_s: float | None
    status: str


def _candidate(item):
    """解析消息中的一项；字段缺失、坐标非有限或四元数退化时抛 ValueError

    使用 ``detection.results[0]`` 的位姿：位置是可见面重心，四元数表示平面
    局部坐标系的姿态。法向取该坐标系局部 +Z 在相机光学系中的方向
    """
    if not item.detection.results:
        raise ValueError('candidate.results is empty')

    result = item.detection.results[0]
    p = result.pose.pose.position
    q = result.pose.pose.orientation
    position = tuple(float(v) for v in (p.x, p.y, p.z))
    quaternion = tuple(float(v) for v in (q.x, q.y, q.z, q.w))
    score = float(result.hypothesis.score)

    if (not all(math.isfinite(v) for v in (*position, *quaternion, score))
            or position[2] <= 0):
        raise ValueError('candidate contains invalid coordinates or score')

    length = math.hypot(*quaternion)
    if not math.isfinite(length) or length <= 1e-9:
        raise ValueError('candidate quaternion is degenerate')

    x, y, z, w = (v / length for v in quaternion)
    # 四元数旋转矩阵的第三列，即局部 +Z 在光学系的方向。
    normal = (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y))
    return RgbdCandidate(
        class_id=int(item.class_id),
        color_id=int(item.color_id),
        class_name=str(result.hypothesis.class_id),
        score=score,
        position_m=position,
        normal=normal,
    )


class RgbdState:
    """与 ROS 无关的线程安全缓存，便于无相机测试

    max_age_s 默认 0.5，沿用视觉接收后有效期作为交接初值，不代表总链路延迟
    clock 默认为单调时钟；测试可注入可控时钟
    """

    def __init__(self, max_age_s=DEFAULT_MAX_AGE_S, clock=time.monotonic):
        """建立空缓存；有效期必须为有限正数，否则抛 ValueError。"""
        if not math.isfinite(max_age_s) or max_age_s <= 0:
            raise ValueError(f'max_age_s={max_age_s!r}; expected a finite positive number')
        self._max_age = max_age_s
        self._clock = clock
        self._lock = threading.Lock()
        self._stamp = 0
        self._frame = ''
        self._candidates = ()
        self._received = None
        self._status = 'waiting'
        self._invalid_candidates = 0

    def update(self, msg):
        """整帧替换缓存，空或损坏输入不能保留上一帧目标。

        :param msg: 含 header 和 candidates 的 ROS 消息
        :return: 本帧被跳过的坏候选数；closed 后忽略更新
        """
        with self._lock:
            if self._status == 'closed':
                return 0

            self._received = self._clock()
            self._candidates = ()
            self._stamp, self._frame = 0, ''
            try:
                stamp = msg.header.stamp
                self._stamp = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
                self._frame = str(msg.header.frame_id)
                if self._stamp <= 0 or not self._frame.strip():
                    raise ValueError('missing acquisition stamp or frame')
                rows = list(msg.candidates)
            except (AttributeError, TypeError, ValueError, OverflowError):
                # 损坏的消息头无法解释坐标系，立即撤销整帧。
                self._status = 'invalid'
                return 0

            candidates = []
            invalid = 0
            for item in rows:
                try:
                    candidates.append(_candidate(item))
                except (AttributeError, TypeError, ValueError, OverflowError):
                    # 坏框不影响同一帧的其他框；通过计数和适配器日志暴露。
                    invalid += 1

            self._invalid_candidates += invalid
            self._candidates = tuple(candidates)
            self._status = 'active' if candidates else ('invalid' if invalid else 'empty')
            return invalid

    def snapshot(self):
        """返回不可变快照；超过有效期时返回空候选，不把采集时间当接收时间。"""
        with self._lock:
            age = None if self._received is None else max(0., self._clock() - self._received)
            status = self._status
            candidates = self._candidates
            if status == 'active' and age > self._max_age:
                status, candidates = 'stale', ()
            return RgbdSnapshot(self._stamp, self._frame, candidates, age, status)

    @property
    def invalid_candidates(self):
        """返回从启动至今跳过的坏候选数，供诊断读取。"""
        with self._lock:
            return self._invalid_candidates

    def clear(self, status='waiting'):
        """清空当前帧但保持适配器可继续接收。

        用于 enable/disable 切换：开启时不能沿用关闭期间的旧目标，
        关闭时也要立即撤销最后一份候选。closed 状态不会被 clear 覆盖。
        """
        with self._lock:
            if self._status == 'closed':
                return
            self._stamp, self._frame = 0, ''
            self._candidates = ()
            self._received = None
            self._status = status

    def close(self):
        """撤销全部候选并拒绝后续更新；重复调用无副作用。"""
        with self._lock:
            self._status, self._candidates = 'closed', ()


class RgbdAdapter:
    """挂到已由主逻辑初始化并 spin 的 ROS 节点上，不创建第二个 executor。

    用法::

        adapter = RgbdAdapter(RosBridgeNodeInstance)
        snapshot = adapter.snapshot()
        ...
        await adapter.enable()
        ...
        await adapter.disable()
        adapter.close()

    导入本模块不要求启动 ROS；构造适配器时才导入消息类型和 service 类型。
    """

    def __init__(self, node, topic=DEFAULT_TOPIC, max_age_s=DEFAULT_MAX_AGE_S,
                 control_service=DEFAULT_CONTROL_SERVICE,
                 service_timeout_s=DEFAULT_SERVICE_TIMEOUT_S):
        """建立候选订阅和视觉开关 service client。

        control_service=None 时只保留旧的只读订阅行为；
        service_timeout_s 只约束 enable/disable 的异步等待。
        """
        from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                               ReliabilityPolicy)
        from std_srvs.srv import SetBool
        from vision_interfaces.msg import RgbdCandidateArray

        if not math.isfinite(service_timeout_s) or service_timeout_s <= 0:
            raise ValueError(
                f'service_timeout_s={service_timeout_s!r}; expected a finite positive number')

        self._node = node
        self._state = RgbdState(max_age_s)
        self._enabled = None  # None=尚未调用过开关，True/False=已知状态
        self._enabled_lock = threading.Lock()
        self._service_timeout_s = float(service_timeout_s)
        self._control_service = control_service or None
        self._service_type = SetBool
        self._control_client = (
            node.create_client(SetBool, control_service)
            if self._control_service else None
        )

        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._subscription = node.create_subscription(
            RgbdCandidateArray, topic, self._receive, qos)

    def _receive(self, msg):
        """ROS 线程只更新快照；关闭后忽略视觉侧迟到的旧帧。"""
        with self._enabled_lock:
            enabled = self._enabled
        if enabled is False:
            return

        invalid = self._state.update(msg)
        if invalid:
            self._node.get_logger().warning(f'RGBD: ignored {invalid} invalid candidates')

    def snapshot(self):
        """供业务线程读取当前快照；关闭本地开关后不返回旧候选。"""
        snapshot = self._state.snapshot()
        if snapshot.status == 'closed':
            return snapshot

        with self._enabled_lock:
            enabled = self._enabled
        if enabled is False:
            return RgbdSnapshot(0, '', (), None, 'disabled')
        return snapshot

    @property
    def enabled(self):
        """返回本地已知开关状态；None 表示尚未调用过 enable/disable。"""
        with self._enabled_lock:
            return self._enabled

    async def set_enabled(self, enabled: bool, timeout_s=None) -> bool:
        """异步调用视觉开关 service；成功返回 True。

        使用 call_async + asyncio 轮询，不调用 spin_until_future_complete，
        不在 ROS executor 线程里同步等待。service 响应由主逻辑 executor 处理。
        """
        client = self._control_client
        if client is None:
            self._node.get_logger().warning(
                'RGBD: control service disabled (control_service=None)')
            return False

        timeout = self._service_timeout_s if timeout_s is None else float(timeout_s)
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError(f'timeout_s={timeout!r}; expected a finite positive number')

        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout

        # 服务发现本身也是异步等待；不阻塞 executor。
        while not client.service_is_ready():
            if loop.time() >= deadline:
                self._node.get_logger().warning(
                    f'RGBD: service {self._control_service!r} not ready')
                return False
            await asyncio.sleep(0.02)

        request = self._service_type.Request()
        request.data = bool(enabled)
        future = client.call_async(request)

        while not future.done():
            if loop.time() >= deadline:
                future.cancel()
                self._node.get_logger().warning(
                    f'RGBD: service {self._control_service!r} '
                    f'enable={enabled} timed out')
                return False
            await asyncio.sleep(0.01)

        try:
            response = future.result()
        except Exception as exc:
            self._node.get_logger().error(
                f'RGBD: service {self._control_service!r} failed: {exc!r}')
            return False

        if response is None or not response.success:
            message = '' if response is None else str(response.message)
            self._node.get_logger().warning(
                f'RGBD: service {self._control_service!r} '
                f'enable={enabled} rejected: {message}')
            return False

        # 先清本地旧帧，再发布/启用新状态，避免切换期间沿用旧候选。
        if enabled:
            self._state.clear('waiting')
            with self._enabled_lock:
                self._enabled = True
        else:
            with self._enabled_lock:
                self._enabled = False
            self._state.clear('disabled')

        self._node.get_logger().info(
            f'RGBD: enabled={bool(enabled)} via {self._control_service!r}')
        return True

    async def enable(self, timeout_s=None) -> bool:
        """开启视觉图像计算。"""
        return await self.set_enabled(True, timeout_s)

    async def disable(self, timeout_s=None) -> bool:
        """关闭视觉图像计算；本地快照立即撤销候选。"""
        return await self.set_enabled(False, timeout_s)

    @property
    def invalid_candidates(self):
        """返回从启动至今跳过的坏候选数"""
        return self._state.invalid_candidates

    def close(self):
        """撤销状态、移除订阅和 service client；不关闭主逻辑 ROS 上下文。"""
        self._state.close()
        with self._enabled_lock:
            self._enabled = False
        if self._subscription is not None:
            self._node.destroy_subscription(self._subscription)
            self._subscription = None
        if self._control_client is not None:
            self._node.destroy_client(self._control_client)
            self._control_client = None

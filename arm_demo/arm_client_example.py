"""机械臂侧本地联调示例：命令相机拍照 (/rgbd_arm/capture) 并读取 /rgbd_arm/targets。

用法（确保已 source ROS 2 与 install-arm/setup.bash；未设置 ROS_DOMAIN_ID 时默认使用 74）：
    python3 arm_demo/arm_client_example.py
"""

import math
import os

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_srvs.srv import Trigger
from vision_interfaces.msg import ArmTargets


class ArmVisionClient(Node):
    """演示机械臂如何先命令拍照，再从 msg.targets 读取状态、中心、偏航角与可吸状态。"""

    def __init__(self):
        super().__init__('arm_vision_client_demo')
        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.latest_msg: ArmTargets | None = None
        self.create_subscription(ArmTargets, '/rgbd_arm/targets', self._on_targets, qos)
        self.capture_client = self.create_client(Trigger, '/rgbd_arm/capture')

    def _on_targets(self, msg: ArmTargets):
        self.latest_msg = msg
        self.get_logger().info(
            f'收到 /rgbd_arm/targets ({msg.header.frame_id}, '
            f'total={len(msg.targets)}): {msg.status_text}'
        )
        for idx, t in enumerate(t for t in msg.targets if t.graspable):
            self.get_logger().info(
                f'  可吸 #{idx}: state={t.state} '
                f'center=({t.center.x:+.4f}, {t.center.y:+.4f}, {t.center.z:+.4f})m '
                f'yaw={t.yaw_rad:+.3f}rad ({math.degrees(t.yaw_rad):+.1f}deg)'
            )

    def trigger_once(self, timeout_s: float = 5.0) -> bool:
        if not self.capture_client.wait_for_service(timeout_sec=timeout_s):
            self.get_logger().error('/rgbd_arm/capture 服务不可用，请先启动 rgbd_arm.launch.py')
            return False
        future = self.capture_client.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout_s)
        resp = future.result()
        if resp is None:
            self.get_logger().error('调用 /rgbd_arm/capture 超时')
            return False
        self.get_logger().info(f'拍照服务返回 success={resp.success}: {resp.message}')
        return bool(resp.success)


def main():
    os.environ.setdefault('ROS_DOMAIN_ID', '74')
    rclpy.init()
    node = ArmVisionClient()
    node.get_logger().info(f'ROS_DOMAIN_ID={os.environ["ROS_DOMAIN_ID"]}')
    try:
        if node.trigger_once():
            for _ in range(10):
                rclpy.spin_once(node, timeout_sec=0.05)
                if node.latest_msg is not None:
                    break
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

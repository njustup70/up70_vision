"""机械臂侧本地联调示例：命令相机拍照 (/rgbd_arm/capture) 并读取 /rgbd_arm/targets。

用法（确保已 source ROS 2 与 ros2_ws/install/setup.bash）：
    python3 lab/arm_client_example.py
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_srvs.srv import Trigger
from vision_interfaces.msg import ArmTargets


class ArmVisionClient(Node):
    """演示机械臂如何先命令拍照，再接收左右塔顶上表面中心与地面状态。"""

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
            f'收到 /rgbd_arm/targets ({msg.header.frame_id}, timestamp_ns={msg.timestamp_ns}): '
            f'left_top=({msg.left_top_valid}, {msg.left_top_center.x:.4f}, '
            f'{msg.left_top_center.y:.4f}, {msg.left_top_center.z:.4f})m | '
            f'right_top=({msg.right_top_valid}, {msg.right_top_center.x:.4f}, '
            f'{msg.right_top_center.y:.4f}, {msg.right_top_center.z:.4f})m | '
            f'left_block={msg.left_block_state}({msg.left_block_label}) | '
            f'right_block={msg.right_block_state}({msg.right_block_label})'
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
    rclpy.init()
    node = ArmVisionClient()
    try:
        if node.trigger_once():
            # 稍作 spin 确保回调收到刚发布的 ArmTargets 消息
            for _ in range(10):
                rclpy.spin_once(node, timeout_sec=0.05)
                if node.latest_msg is not None:
                    break
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

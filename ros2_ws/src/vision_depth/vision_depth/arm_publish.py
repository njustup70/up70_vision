"""将俯视吸盘机械臂视觉结果发布为极简 ROS 2 话题 (/rgbd_arm/targets) 及 RViz 标记。"""

import math

from geometry_msgs.msg import Point
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Header
from vision_interfaces.msg import ArmTarget, ArmTargets
from visualization_msgs.msg import Marker, MarkerArray


def format_scene_summary(scene: dict) -> str:
    """生成可读单行摘要，用于服务响应、日志与状态字段。"""
    parts = []
    if scene.get('warning'):
        parts.append(f"WARN={scene['warning']}")
    targets = scene.get('targets') or []
    parts.append(f'N={len(targets)}')
    for idx, gt in enumerate(targets[:4]):
        x, y, z = gt['center_m']
        yaw_deg = math.degrees(float(gt['yaw_rad']))
        ok_tag = 'ok' if gt.get('graspable', True) else 'no'
        parts.append(
            f"#{idx}:st={gt['state']}({gt['label']},{ok_tag})@"
            f"({x:+.3f},{y:+.3f},{z:+.3f})m yaw={yaw_deg:+.1f}d"
        )
    return ' '.join(parts)


def _build_arm_target_msg(gt: dict) -> ArmTarget:
    msg = ArmTarget()
    msg.state = int(gt.get('state', 0))
    cx, cy, cz = gt.get('center_m', [0.0, 0.0, 0.0])
    msg.center = Point(x=float(cx), y=float(cy), z=float(cz))
    msg.yaw_rad = float(gt.get('yaw_rad', 0.0))
    msg.graspable = bool(gt.get('graspable', False))
    return msg


class ArmTargetsPublisher:
    """发布 /rgbd_arm/targets 与 /rgbd_arm/markers。"""

    def __init__(self, node, topic='/rgbd_arm/targets', marker_topic='/rgbd_arm/markers'):
        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.targets = node.create_publisher(ArmTargets, topic, qos)
        self.markers = node.create_publisher(MarkerArray, marker_topic, qos)
        self.published_count = 0

    def publish(self, result: dict) -> str:
        """构建并发布精简版 ArmTargets 与对应的 RViz MarkerArray，返回摘要字符串。"""
        scene = result['scene']
        summary = format_scene_summary(scene)

        header = Header()
        stamp = int(result['pair']['depth_stamp_ns'])
        header.stamp.sec, header.stamp.nanosec = divmod(stamp, 1_000_000_000)
        header.frame_id = str(result['di']['frame_id'])

        msg = ArmTargets()
        msg.header = header
        msg.targets = [_build_arm_target_msg(gt) for gt in (scene.get('targets') or [])]
        msg.status_text = summary

        self.targets.publish(msg)
        self.markers.publish(self._build_markers(header, scene))
        self.published_count += 1
        return summary

    def _build_markers(self, header: Header, scene: dict) -> MarkerArray:
        """为每个物块生成中心球、XY 偏航角箭头及文字标记，供 RViz 核对方向。"""
        array = MarkerArray()
        clear = Marker()
        clear.header = header
        clear.action = Marker.DELETEALL
        array.markers.append(clear)

        mid = 0
        for idx_g, gt in enumerate(scene.get('targets') or []):
            px, py, pz = gt['center_m']
            yaw = float(gt.get('yaw_rad', 0.0))
            rgb = (0.2, 0.95, 0.3) if gt.get('graspable', True) else (1.0, 0.25, 0.2)

            sphere = Marker()
            sphere.header = header
            sphere.ns = 'arm_targets'
            sphere.id = mid
            mid += 1
            sphere.type = Marker.SPHERE
            sphere.action = Marker.ADD
            sphere.pose.position = Point(x=px, y=py, z=pz)
            sphere.pose.orientation.w = 1.0
            sphere.scale.x = sphere.scale.y = sphere.scale.z = 0.025
            sphere.color.r, sphere.color.g, sphere.color.b, sphere.color.a = (*rgb, 1.0)
            array.markers.append(sphere)

            arrow = Marker()
            arrow.header = header
            arrow.ns = 'arm_targets'
            arrow.id = mid
            mid += 1
            arrow.type = Marker.ARROW
            arrow.action = Marker.ADD
            arrow.pose.orientation.w = 1.0
            arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.008, 0.016, 0.02
            arrow.color.r, arrow.color.g, arrow.color.b, arrow.color.a = (*rgb, 1.0)
            arrow.points = [
                Point(x=px, y=py, z=pz),
                Point(x=px + 0.09 * math.cos(yaw), y=py + 0.09 * math.sin(yaw), z=pz),
            ]
            array.markers.append(arrow)

            text = Marker()
            text.header = header
            text.ns = 'arm_targets'
            text.id = mid
            mid += 1
            text.type = Marker.TEXT_VIEW_FACING
            text.action = Marker.ADD
            text.pose.position = Point(x=px, y=py - 0.04, z=pz)
            text.pose.orientation.w = 1.0
            text.scale.z = 0.032
            text.color.r, text.color.g, text.color.b, text.color.a = (*rgb, 1.0)
            text.text = (
                f"#{idx_g}|st={gt['state']}({gt['label']})|"
                f"yaw={math.degrees(yaw):+.1f}d|({px:+.3f},{py:+.3f})m"
            )
            array.markers.append(text)

        return array

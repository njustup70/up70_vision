"""将俯视机械臂视觉结果发布为单一 ROS 2 话题 (/rgbd_arm/targets) 及 RViz 标记。"""

from geometry_msgs.msg import Point, Vector3
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Header
from vision_interfaces.msg import ArmTargets
from visualization_msgs.msg import Marker, MarkerArray


def format_scene_summary(scene: dict) -> str:
    """生成可读单行摘要，用于服务响应、日志与状态字段。"""
    parts = []
    for name, key in (('L_TOP', 'left_top'), ('R_TOP', 'right_top')):
        top = scene[key]
        if top['valid']:
            x, y, z = top['center_m']
            parts.append(f'{name}=({x:.4f},{y:.4f},{z:.4f})m')
        else:
            parts.append(f'{name}=none')
    for name, key in (('L_BLK', 'left_block'), ('R_BLK', 'right_block')):
        blk = scene[key]
        parts.append(f"{name}={blk['state']}({blk['label']})")
    return ' '.join(parts)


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
        """构建并发布 ArmTargets 与对应的 RViz MarkerArray，返回摘要字符串。"""
        scene = result['scene']
        summary = format_scene_summary(scene)

        header = Header()
        stamp = int(result['pair']['depth_stamp_ns'])
        header.stamp.sec, header.stamp.nanosec = divmod(stamp, 1_000_000_000)
        header.frame_id = str(result['di']['frame_id'])

        msg = ArmTargets()
        msg.header = header
        msg.timestamp_ns = stamp

        lt = scene['left_top']
        msg.left_top_valid = bool(lt['valid'])
        msg.left_top_center = Point(
            x=float(lt['center_m'][0]),
            y=float(lt['center_m'][1]),
            z=float(lt['center_m'][2]),
        )
        msg.left_top_normal = Vector3(
            x=float(lt['normal'][0]),
            y=float(lt['normal'][1]),
            z=float(lt['normal'][2]),
        )
        msg.left_top_confidence = float(lt.get('confidence', 0.0))

        rt = scene['right_top']
        msg.right_top_valid = bool(rt['valid'])
        msg.right_top_center = Point(
            x=float(rt['center_m'][0]),
            y=float(rt['center_m'][1]),
            z=float(rt['center_m'][2]),
        )
        msg.right_top_normal = Vector3(
            x=float(rt['normal'][0]),
            y=float(rt['normal'][1]),
            z=float(rt['normal'][2]),
        )
        msg.right_top_confidence = float(rt.get('confidence', 0.0))

        lb = scene['left_block']
        rb = scene['right_block']
        msg.left_block_valid = bool(lb['valid'])
        msg.right_block_valid = bool(rb['valid'])
        msg.left_block_state = int(lb['state'])
        msg.right_block_state = int(rb['state'])
        msg.left_block_label = str(lb['label'])
        msg.right_block_label = str(rb['label'])
        msg.status_text = summary

        self.targets.publish(msg)
        self.markers.publish(self._build_markers(header, scene))
        self.published_count += 1
        return summary

    def _build_markers(self, header: Header, scene: dict) -> MarkerArray:
        """生成塔顶上表面中心球/法向箭头及地面物块状态文字标记。"""
        array = MarkerArray()
        clear = Marker()
        clear.header = header
        clear.action = Marker.DELETEALL
        array.markers.append(clear)

        mid = 0
        for label, key, rgb in (
            ('L_TOP', 'left_top', (0.0, 1.0, 0.2)),
            ('R_TOP', 'right_top', (0.0, 0.85, 1.0)),
        ):
            top = scene[key]
            if not top['valid']:
                continue
            px, py, pz = top['center_m']
            nx, ny, nz = top['normal']

            sphere = Marker()
            sphere.header = header
            sphere.ns = 'arm_tops'
            sphere.id = mid
            mid += 1
            sphere.type = Marker.SPHERE
            sphere.action = Marker.ADD
            sphere.pose.position = Point(x=px, y=py, z=pz)
            sphere.pose.orientation.w = 1.0
            sphere.scale.x = sphere.scale.y = sphere.scale.z = 0.03
            sphere.color.r, sphere.color.g, sphere.color.b, sphere.color.a = (*rgb, 1.0)
            array.markers.append(sphere)

            arrow = Marker()
            arrow.header = header
            arrow.ns = 'arm_tops'
            arrow.id = mid
            mid += 1
            arrow.type = Marker.ARROW
            arrow.action = Marker.ADD
            arrow.pose.orientation.w = 1.0
            arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.008, 0.016, 0.02
            arrow.color.r, arrow.color.g, arrow.color.b, arrow.color.a = (*rgb, 1.0)
            arrow.points = [
                Point(x=px, y=py, z=pz),
                Point(x=px + 0.1 * nx, y=py + 0.1 * ny, z=pz + 0.1 * nz),
            ]
            array.markers.append(arrow)

            text = Marker()
            text.header = header
            text.ns = 'arm_tops'
            text.id = mid
            mid += 1
            text.type = Marker.TEXT_VIEW_FACING
            text.action = Marker.ADD
            text.pose.position = Point(x=px, y=py - 0.04, z=pz)
            text.pose.orientation.w = 1.0
            text.scale.z = 0.035
            text.color.r, text.color.g, text.color.b, text.color.a = (*rgb, 1.0)
            text.text = f'{label}|({px:.3f},{py:.3f},{pz:.3f})m'
            array.markers.append(text)

        for label, key in (('L_BLK', 'left_block'), ('R_BLK', 'right_block')):
            blk = scene[key]
            if not blk['valid']:
                continue
            px, py, pz = blk['center_m']
            text = Marker()
            text.header = header
            text.ns = 'arm_blocks'
            text.id = mid
            mid += 1
            text.type = Marker.TEXT_VIEW_FACING
            text.action = Marker.ADD
            text.pose.position = Point(x=px, y=py - 0.04, z=pz)
            text.pose.orientation.w = 1.0
            text.scale.z = 0.035
            text.color.r, text.color.g, text.color.b, text.color.a = (1.0, 0.7, 0.1, 1.0)
            text.text = f"{label}|state={blk['state']}|{blk['label']}"
            array.markers.append(text)

        return array

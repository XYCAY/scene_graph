"""数据源：从 rosbag 读取图像、cloud_slam 与位姿，按时间戳对齐成帧。

在线版本（ROS2 订阅）只需实现同样的 Frame 迭代接口，后续处理模块不变。
"""
from collections import deque
from dataclasses import dataclass
import math

import cv2
import numpy as np
import rosbag2_py
import tf2_ros
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.serialization import deserialize_message
from rclpy.time import Time
from sensor_msgs.msg import CompressedImage, PointCloud2
from sensor_msgs_py import point_cloud2
from tf2_msgs.msg import TFMessage

from .geometry import transform_matrix, voxel_downsample


@dataclass
class Frame:
    index: int
    stamp_ns: int
    image: np.ndarray
    cloud_odom: np.ndarray      # 最近 cloud_window 帧累积点云（global_frame）
    T_camera_odom: np.ndarray


def stamp_ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def open_bag(path):
    reader = rosbag2_py.SequentialReader()
    storage = "mcap" if any(p.suffix == ".mcap" for p in path.glob("*")) else "sqlite3"
    reader.open(rosbag2_py.StorageOptions(uri=str(path), storage_id=storage),
                rosbag2_py.ConverterOptions("", ""))
    return reader


def read_cloud(message):
    # 零拷贝快速路径：标准小端 FLOAT32 x(0), y(4), z(8) PointCloud2（比 sensor_msgs_py 快约 300 倍）
    fields = message.fields
    if (
        not message.is_bigendian
        and message.point_step >= 12
        and len(fields) >= 3
        and fields[0].name == "x" and fields[0].offset == 0 and fields[0].datatype == 7
        and fields[1].name == "y" and fields[1].offset == 4 and fields[1].datatype == 7
        and fields[2].name == "z" and fields[2].offset == 8 and fields[2].datatype == 7
    ):
        n_pts = message.width * message.height
        if n_pts == 0 or len(message.data) < n_pts * message.point_step:
            return np.empty((0, 3), dtype=np.float32)
        raw = np.frombuffer(message.data, dtype=np.uint8, count=n_pts * message.point_step)
        xyz = raw.reshape(n_pts, message.point_step)[:, :12].copy().view(np.float32).reshape(n_pts, 3)
        valid = np.isfinite(xyz).all(axis=1)
        return xyz[valid] if not valid.all() else xyz

    try:
        points = point_cloud2.read_points_numpy(message, field_names=("x", "y", "z"), skip_nans=True)
        if len(points) == 0:
            return np.empty((0, 3), dtype=np.float32)
        return np.asarray(points, dtype=np.float32).reshape(-1, 3)
    except AttributeError:
        pts = point_cloud2.read_points(message, field_names=("x", "y", "z"), skip_nans=True)
        if isinstance(pts, np.ndarray) and pts.dtype.names:
            if len(pts) == 0:
                return np.empty((0, 3), dtype=np.float32)
            return np.column_stack([pts["x"], pts["y"], pts["z"]]).astype(np.float32, copy=False)
        pts_list = pts.tolist() if hasattr(pts, "tolist") else list(pts)
        if not pts_list:
            return np.empty((0, 3), dtype=np.float32)
        return np.asarray(pts_list, dtype=np.float32).reshape(-1, 3)


class BagSource:
    def __init__(self, bag_path, cfg):
        self.bag_path = bag_path
        self.cfg = cfg
        self.global_frame = cfg["global_frame"]
        self.stats = {"images": 0, "selected": 0, "frames": 0, "tf_failures": 0, "unpaired": 0}
        self.buffer = self._load_tf()
        self.T_camera_imu = None
        self.trajectory = []

    def _load_tf(self):
        """第一遍：odometry 提供 odom→imu（覆盖整个 bag），/tf 中的其余变换用于相机外参。"""
        reader = open_bag(self.bag_path)
        buffer = tf2_ros.Buffer(cache_time=Duration(seconds=7200))
        imu = self.cfg["imu_frame"]
        odom_topics = set(self.cfg["odometry_topics"])
        while reader.has_next():
            topic, data, _ = reader.read_next()
            if topic in ("/tf", "/tf_static"):
                for transform in deserialize_message(data, TFMessage).transforms:
                    if (transform.header.frame_id, transform.child_frame_id) == (self.global_frame, imu):
                        continue
                    if topic == "/tf_static":
                        buffer.set_transform_static(transform, "bag")
                    else:
                        buffer.set_transform(transform, "bag")
            elif topic in odom_topics:
                odometry = deserialize_message(data, Odometry)
                transform = TransformStamped()
                transform.header = odometry.header
                transform.child_frame_id = odometry.child_frame_id
                p = odometry.pose.pose.position
                transform.transform.translation.x = p.x
                transform.transform.translation.y = p.y
                transform.transform.translation.z = p.z
                transform.transform.rotation = odometry.pose.pose.orientation
                buffer.set_transform(transform, "bag_odometry")
        return buffer

    def camera_pose(self, stamp):
        imu = self.cfg["imu_frame"]
        camera = self.cfg["camera_frame"]
        T_imu_odom = transform_matrix(self.buffer.lookup_transform(imu, self.global_frame, stamp).transform)
        if self.T_camera_imu is None:
            # 相机相对 IMU 刚性固定：用 bag 中第一条可用的直接相机 TF 求一次外参
            direct = self.buffer.lookup_transform(camera, self.global_frame, Time())
            T_camera_odom = transform_matrix(direct.transform)
            T_imu_odom_then = transform_matrix(self.buffer.lookup_transform(
                imu, self.global_frame, Time.from_msg(direct.header.stamp)).transform)
            self.T_camera_imu = T_camera_odom @ np.linalg.inv(T_imu_odom_then)
        return self.T_camera_imu @ T_imu_odom

    def selected(self, index):
        start, end, stride = self.cfg["start"], self.cfg["end"], self.cfg["stride"]
        if index < start or (end >= 0 and index > end):
            return False
        return (index - start) % stride == 0

    def frames(self):
        reader = open_bag(self.bag_path)
        image_topic, cloud_topic = self.cfg["image_topic"], self.cfg["cloud_topic"]
        window = deque(maxlen=max(1, int(self.cfg["cloud_window"])))
        pending = {}        # stamp → (index, CompressedImage)，等待同时间戳点云
        image_index = -1
        while reader.has_next():
            topic, data, _ = reader.read_next()
            if topic == image_topic:
                image_index += 1
                self.stats["images"] += 1
                if not self.selected(image_index):
                    continue
                self.stats["selected"] += 1
                message = deserialize_message(data, CompressedImage)
                key = stamp_ns(message.header.stamp)
                match = next((i for i, (k, _) in enumerate(window) if k == key), None)
                if match is not None:
                    frame = self._make_frame(image_index, message, window)
                    if frame is not None:
                        yield frame
                else:
                    pending[key] = (image_index, message)
            elif topic == cloud_topic:
                message = deserialize_message(data, PointCloud2)
                key = stamp_ns(message.header.stamp)
                cloud = read_cloud(message)
                window.append((key, cloud))
                self._accumulate_map(cloud)
                if key in pending:
                    index, image = pending.pop(key)
                    frame = self._make_frame(index, image, window)
                    if frame is not None:
                        yield frame
                # 丢弃 1 s 以上仍未配对的图像
                for old in [k for k in pending if k < key - 1_000_000_000]:
                    pending.pop(old)
                    self.stats["unpaired"] += 1
        self.stats["unpaired"] += len(pending)

    def _make_frame(self, index, image_message, window):
        try:
            T_camera_odom = self.camera_pose(Time.from_msg(image_message.header.stamp))
        except Exception as error:  # noqa: BLE001 — TF 外推等
            self.stats["tf_failures"] += 1
            print(f"[source] frame {index}: TF unavailable: {error}", flush=True)
            return None
        image = cv2.imdecode(np.frombuffer(bytes(image_message.data), np.uint8), cv2.IMREAD_COLOR)
        cloud = np.concatenate([c for _, c in window]) if window else np.empty((0, 3), np.float32)
        T_odom_camera = np.linalg.inv(T_camera_odom)
        cam_pos = T_odom_camera[:3, 3]
        cam_fwd = T_odom_camera[:3, 2]
        self.trajectory.append({
            "frame_index": index,
            "stamp_ns": stamp_ns(image_message.header.stamp),
            "position": [float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])],
            "forward_yaw": float(math.atan2(cam_fwd[1], cam_fwd[0])),
        })
        self.stats["frames"] += 1
        return Frame(index, stamp_ns(image_message.header.stamp), image, cloud, T_camera_odom)

    def _accumulate_map(self, cloud):
        """累积全局地图（仅用于可视化）：每 5 帧取一帧，体素降采样。"""
        self._map_counter = getattr(self, "_map_counter", 0) + 1
        if self._map_counter % 5:
            return
        voxel = self.cfg.get("map_voxel_m", 0.05)
        chunks = getattr(self, "_map_chunks", [])
        chunks.append(voxel_downsample(cloud, voxel))
        if sum(len(c) for c in chunks) > 400_000:
            chunks = [voxel_downsample(np.concatenate(chunks), voxel)]
        self._map_chunks = chunks

    def map_points(self):
        chunks = getattr(self, "_map_chunks", [])
        if not chunks:
            return np.empty((0, 3), np.float32)
        return voxel_downsample(np.concatenate(chunks), self.cfg.get("map_voxel_m", 0.05))

    def last_cloud_iter(self):
        """供可视化：逐条返回全部 cloud_slam（odom 系）。"""
        reader = open_bag(self.bag_path)
        while reader.has_next():
            topic, data, _ = reader.read_next()
            if topic == self.cfg["cloud_topic"]:
                yield read_cloud(deserialize_message(data, PointCloud2))

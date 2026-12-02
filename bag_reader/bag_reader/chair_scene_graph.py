import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
import rosbag2_py
import tf2_ros
import yaml
from rclpy.duration import Duration
from rclpy.serialization import deserialize_message
from rclpy.time import Time
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CompressedImage, PointCloud2
from sensor_msgs_py import point_cloud2
from tf2_msgs.msg import TFMessage
from ultralytics import YOLO


def stamp_key(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def quaternion_matrix(x, y, z, w):
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def transform_matrix(transform):
    translation = transform.translation
    rotation = transform.rotation
    matrix = np.eye(4)
    matrix[:3, :3] = quaternion_matrix(rotation.x, rotation.y, rotation.z, rotation.w)
    matrix[:3, 3] = [translation.x, translation.y, translation.z]
    return matrix


def open_bag(path):
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(path), storage_id="sqlite3"),
        rosbag2_py.ConverterOptions("", ""),
    )
    return reader


def load_tf_buffer(bag_path):
    reader = open_bag(bag_path)
    buffer = tf2_ros.Buffer(cache_time=Duration(seconds=7200))
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == "/tf":
            message = deserialize_message(data, TFMessage)
            for transform in message.transforms:
                if (transform.header.frame_id, transform.child_frame_id) != ("odom", "imu"):
                    buffer.set_transform(transform, "bag")
        elif topic in ("/odin1/odometry", "/odin1/odometry_highfreq"):
            odometry = deserialize_message(data, Odometry)
            transform = TransformStamped()
            transform.header = odometry.header
            transform.child_frame_id = odometry.child_frame_id
            transform.transform.translation.x = odometry.pose.pose.position.x
            transform.transform.translation.y = odometry.pose.pose.position.y
            transform.transform.translation.z = odometry.pose.pose.position.z
            transform.transform.rotation = odometry.pose.pose.orientation
            buffer.set_transform(transform, "bag_odometry")
    return buffer


def read_cloud(message):
    points = point_cloud2.read_points(
        message, field_names=("x", "y", "z"), skip_nans=True)
    if len(points) == 0:
        return np.empty((0, 3), dtype=np.float32)
    return np.asarray(points.tolist(), dtype=np.float32).reshape(-1, 3)


def project_points(points_camera, calibration):
    if len(points_camera) == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0)
    norms = np.linalg.norm(points_camera, axis=1)
    valid = (points_camera[:, 2] > 0.05) & (norms > 0.05)
    points = points_camera[valid]
    norms = norms[valid]
    if len(points) == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), valid

    theta = np.arccos(np.clip(points[:, 2] / norms, -1.0, 1.0))
    theta_d = theta * (1 + theta * (
        calibration["k2"] + theta * (
            calibration["k3"] + theta * (
                calibration["k4"] + theta * (
                    calibration["k5"] + theta * (
                        calibration["k6"] + theta * calibration["k7"]))))))
    radius = np.linalg.norm(points[:, :2], axis=1)
    scale = np.divide(theta_d, radius, out=np.zeros_like(theta_d), where=radius > 1e-8)
    xd = points[:, 0] * scale
    yd = points[:, 1] * scale
    u = np.rint(calibration["A11"] * xd + calibration["A12"] * yd + calibration["u0"]).astype(np.int32)
    v = np.rint(calibration["A22"] * yd + calibration["v0"]).astype(np.int32)
    inside = ((u >= 0) & (u < calibration["image_width"]) &
              (v >= 0) & (v < calibration["image_height"]))
    u[~inside] = -1
    v[~inside] = -1
    return u, v, valid


def robust_chair_geometry(points_camera, T_camera_odom):
    if len(points_camera) < 8:
        return None, None
    depths = points_camera[:, 2]
    median_depth = float(np.median(depths))
    mad = float(np.median(np.abs(depths - median_depth)))
    tolerance = max(0.30, 3.0 * 1.4826 * mad)
    keep = np.abs(depths - median_depth) <= tolerance
    points_camera = points_camera[keep]
    if len(points_camera) < 8:
        return None, None

    T_odom_camera = np.linalg.inv(T_camera_odom)
    points_odom = points_camera @ T_odom_camera[:3, :3].T + T_odom_camera[:3, 3]
    position = np.median(points_odom, axis=0)
    lower = np.percentile(points_odom, 2, axis=0)
    upper = np.percentile(points_odom, 98, axis=0)
    if np.any(upper - lower > np.array([2.0, 2.0, 1.8])):
        return None, None
    return {
        "position": position.tolist(),
        "aabb": {"min": lower.tolist(), "max": upper.tolist()},
        "valid_point_count": int(len(points_odom)),
        "depth_median_m": median_depth,
    }, points_odom


def mask_to_original(mask, shape):
    mask = mask.cpu().numpy()
    if mask.shape != shape:
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return mask > 0.5


def distance_xy_aabb(first, second):
    a_min, a_max = np.array(first["min"]), np.array(first["max"])
    b_min, b_max = np.array(second["min"]), np.array(second["max"])
    dx = max(float(a_min[0] - b_max[0]), float(b_min[0] - a_max[0]), 0.0)
    dy = max(float(a_min[1] - b_max[1]), float(b_min[1] - a_max[1]), 0.0)
    return math.hypot(dx, dy)


def atomic_json_write(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def save_top_down_plot(path, objects, edges):
    if not objects:
        image = np.full((240, 640, 3), 255, dtype=np.uint8)
        cv2.putText(image, "No confirmed chairs", (120, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
        cv2.imwrite(str(path), image)
        return
    coordinates = []
    for obj in objects:
        coordinates.extend([obj["geometry"]["aabb"]["min"][:2], obj["geometry"]["aabb"]["max"][:2]])
    coordinates = np.array(coordinates)
    lower = coordinates.min(axis=0) - 0.5
    upper = coordinates.max(axis=0) + 0.5
    scale = 100.0
    width = max(640, int((upper[0] - lower[0]) * scale))
    height = max(480, int((upper[1] - lower[1]) * scale))
    image = np.full((height, width, 3), 255, dtype=np.uint8)

    def pixel(point):
        return (int((point[0] - lower[0]) * scale), int(height - (point[1] - lower[1]) * scale))

    by_id = {obj["id"]: obj for obj in objects}
    for edge in edges:
        first = by_id[edge["source"]]["geometry"]["position"]
        second = by_id[edge["target"]]["geometry"]["position"]
        cv2.line(image, pixel(first), pixel(second), (60, 180, 60), 2)
        midpoint = (np.array(first[:2]) + np.array(second[:2])) / 2
        cv2.putText(image, f"near {edge['evidence']['distance_m']:.2f}m", pixel(midpoint),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 130, 0), 1)
    for obj in objects:
        aabb = obj["geometry"]["aabb"]
        cv2.rectangle(image, pixel([aabb["min"][0], aabb["max"][1]]),
                      pixel([aabb["max"][0], aabb["min"][1]]), (200, 120, 0), 2)
        position = obj["geometry"]["position"]
        center = pixel(position)
        cv2.circle(image, center, 4, (0, 0, 220), -1)
        cv2.putText(image, obj["id"], (center[0] + 6, center[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 180), 2)
    cv2.putText(image, "odom XY, meters", (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    cv2.imwrite(str(path), image)


class ChairGraphBuilder:
    def __init__(self, args):
        self.args = args
        self.output = Path(args.output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.debug_dir = self.output / "debug"
        if args.debug:
            self.debug_dir.mkdir(exist_ok=True)
        self.calibration = yaml.safe_load(Path(args.calibration).read_text(encoding="utf-8"))["cam_0"]
        shutil.copyfile(args.calibration, self.output / "calib.yaml")
        self.model = YOLO(args.weights)
        self.tf_buffer = load_tf_buffer(args.bag)
        self.T_camera_imu = None
        self.nodes = {}
        self.observations = []
        self.next_node_id = 1
        self.image_index = -1
        self.processed_count = 0

    def selected(self, index):
        if index < self.args.start or (self.args.end >= 0 and index > self.args.end):
            return False
        return (index - self.args.start) % self.args.stride == 0

    def run(self):
        reader = open_bag(self.args.bag)
        pending = {}
        while reader.has_next():
            topic, data, _ = reader.read_next()
            if topic == "/odin1/image/compressed":
                self.image_index += 1
                image = deserialize_message(data, CompressedImage)
                key = stamp_key(image.header.stamp)
                if not self.selected(self.image_index):
                    pending.pop(key, None)
                    continue
                pending.setdefault(key, {})["image"] = image
                pending[key]["index"] = self.image_index
            elif topic == "/odin1/cloud_slam":
                cloud = deserialize_message(data, PointCloud2)
                key = stamp_key(cloud.header.stamp)
                pending.setdefault(key, {})["cloud"] = cloud
            else:
                continue

            if key in pending and "image" in pending[key] and "cloud" in pending[key]:
                frame = pending.pop(key)
                self.process_frame(frame["image"], frame["cloud"], frame["index"])
        self.save()

    def process_frame(self, image, cloud, index):
        frame = cv2.imdecode(np.frombuffer(bytes(image.data), dtype=np.uint8), cv2.IMREAD_COLOR)
        result = self.model.predict(frame, imgsz=self.args.image_size, conf=self.args.confidence, verbose=False)[0]
        points_odom = read_cloud(cloud)
        try:
            stamp = Time.from_msg(image.header.stamp)
            T_imu_odom = transform_matrix(
                self.tf_buffer.lookup_transform("imu", "odom", stamp).transform)
            if self.T_camera_imu is None:
                camera_transform = self.tf_buffer.lookup_transform("camera_0", "odom", Time())
                T_camera_odom_direct = transform_matrix(camera_transform.transform)
                T_imu_odom_at_camera_stamp = transform_matrix(
                    self.tf_buffer.lookup_transform(
                        "imu", "odom", Time.from_msg(camera_transform.header.stamp)).transform)
                self.T_camera_imu = T_camera_odom_direct @ np.linalg.inv(T_imu_odom_at_camera_stamp)
            T_camera_odom = self.T_camera_imu @ T_imu_odom
        except Exception as error:
            print(f"frame {index}: TF unavailable: {error}")
            return
        points_camera = points_odom @ T_camera_odom[:3, :3].T + T_camera_odom[:3, 3]
        u, v, valid = project_points(points_camera, self.calibration)
        projected_camera = points_camera[valid]

        depth_image = np.full(frame.shape[:2], np.inf, dtype=np.float32)
        inside = u >= 0
        np.minimum.at(depth_image, (v[inside], u[inside]), projected_camera[inside, 2])
        visible = inside & (projected_camera[:, 2] <= depth_image[np.clip(v, 0, frame.shape[0] - 1), np.clip(u, 0, frame.shape[1] - 1)] + 0.05)

        frame_observations = []
        if result.masks is not None:
            for box, mask in zip(result.boxes, result.masks.data):
                if result.names[int(box.cls)] != "chair":
                    continue
                mask = mask_to_original(mask, frame.shape[:2])
                selected = visible & mask[np.clip(v, 0, frame.shape[0] - 1), np.clip(u, 0, frame.shape[1] - 1)]
                geometry, selected_odom = robust_chair_geometry(projected_camera[selected], T_camera_odom) if np.count_nonzero(selected) else (None, None)
                if geometry is None:
                    if self.args.debug:
                        print(f"frame {index}: chair rejected, projected points {np.count_nonzero(selected)}")
                    continue
                observation = {
                    "observation_id": f"obs_{len(self.observations) + len(frame_observations):06d}",
                    "frame_index": index,
                    "timestamp_ns": stamp_key(image.header.stamp),
                    "object_id": None,
                    "detection": {
                        "label": "chair",
                        "confidence": round(float(box.conf), 5),
                        "bbox_xywh": [round(float(value), 2) for value in box.xywh[0].tolist()],
                    },
                    "geometry": {
                        "frame": "odom",
                        "position": geometry["position"],
                        "position_type": "pointcloud_median",
                        "aabb": geometry["aabb"],
                        "valid_point_count": geometry["valid_point_count"],
                        "depth_median_m": geometry["depth_median_m"],
                    },
                    "association": {},
                }
                frame_observations.append((observation, selected, box))

        self.associate(frame_observations)
        self.observations.extend(item[0] for item in frame_observations)
        self.processed_count += 1
        if self.args.debug:
            self.save_debug(index, frame, result, u, v, visible, frame_observations)
        print(f"frame {index}: {len(frame_observations)} chair observations, {len(self.nodes)} tracks")

    def associate(self, frame_observations):
        candidates = []
        for observation_index, (observation, _, _) in enumerate(frame_observations):
            position = np.array(observation["geometry"]["position"])
            scores = []
            for node_id, node in self.nodes.items():
                distance = float(np.linalg.norm(position - np.array(node["geometry"]["position"])))
                scores.append({"object_id": node_id, "center_distance_m": round(distance, 4)})
                if distance <= self.args.association_distance:
                    candidates.append((distance, observation_index, node_id))
            observation["association"]["candidates"] = sorted(scores, key=lambda item: item["center_distance_m"])

        used_observations = set()
        used_nodes = set()
        for distance, observation_index, node_id in sorted(candidates):
            if observation_index in used_observations or node_id in used_nodes:
                continue
            used_observations.add(observation_index)
            used_nodes.add(node_id)
            observation = frame_observations[observation_index][0]
            observation["object_id"] = node_id
            observation["association"].update({"decision": "matched", "distance_m": round(distance, 4)})
            self.update_node(self.nodes[node_id], observation)

        for observation_index, (observation, _, _) in enumerate(frame_observations):
            if observation_index in used_observations:
                continue
            node_id = f"obj_{self.next_node_id:06d}"
            self.next_node_id += 1
            observation["object_id"] = node_id
            observation["association"]["decision"] = "created"
            self.nodes[node_id] = self.new_node(node_id, observation)

    def new_node(self, node_id, observation):
        return {
            "id": node_id,
            "semantic": {"label": "chair", "source": "yolo11s_seg"},
            "geometry": {
                "frame": "odom",
                "position": observation["geometry"]["position"],
                "position_type": "median_of_recent_observations",
                "aabb": observation["geometry"]["aabb"],
                "source": "best_observation",
            },
            "tracking": {
                "status": "confirmed" if self.args.min_observations <= 1 else "tentative",
                "observation_count": 1,
                "first_seen_ns": observation["timestamp_ns"],
                "last_seen_ns": observation["timestamp_ns"],
                "first_observation_id": observation["observation_id"],
                "last_observation_id": observation["observation_id"],
            },
            "position_history": [observation["geometry"]["position"]],
            "best_point_count": observation["geometry"]["valid_point_count"],
        }

    def update_node(self, node, observation):
        history = node["position_history"]
        history.append(observation["geometry"]["position"])
        del history[:-10]
        node["geometry"]["position"] = np.median(np.array(history), axis=0).tolist()
        if observation["geometry"]["valid_point_count"] > node["best_point_count"]:
            node["geometry"]["aabb"] = observation["geometry"]["aabb"]
            node["best_point_count"] = observation["geometry"]["valid_point_count"]
        tracking = node["tracking"]
        tracking["observation_count"] += 1
        tracking["last_seen_ns"] = observation["timestamp_ns"]
        tracking["last_observation_id"] = observation["observation_id"]
        if tracking["observation_count"] >= self.args.min_observations:
            tracking["status"] = "confirmed"

    def save_debug(self, index, frame, result, u, v, visible, frame_observations):
        cloud_image = frame.copy()
        for x, y in zip(u[visible][::5], v[visible][::5]):
            cv2.circle(cloud_image, (int(x), int(y)), 1, (0, 255, 0), -1)
        cv2.imwrite(str(self.debug_dir / f"cloud_{index:06d}.jpg"), cloud_image)

        annotated = result.plot()
        for observation, selected, box in frame_observations:
            points_u = u[selected][::3]
            points_v = v[selected][::3]
            for x, y in zip(points_u, points_v):
                cv2.circle(annotated, (int(x), int(y)), 2, (0, 255, 255), -1)
            center = box.xywh[0]
            cv2.putText(annotated, observation["object_id"], (int(center[0] - 40), int(center[1])),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imwrite(str(self.debug_dir / f"frame_{index:06d}.jpg"), annotated)

    def save(self):
        objects = []
        for node in self.nodes.values():
            if node["tracking"]["status"] != "confirmed" and not self.args.include_tentative:
                continue
            objects.append({
                "id": node["id"],
                "semantic": node["semantic"],
                "geometry": node["geometry"],
                "tracking": node["tracking"],
            })
        objects.sort(key=lambda item: item["id"])

        edges = []
        for first_index, first in enumerate(objects):
            for second in objects[first_index + 1:]:
                distance = distance_xy_aabb(first["geometry"]["aabb"], second["geometry"]["aabb"])
                if distance <= self.args.near_distance:
                    edges.append({
                        "id": f"near:{first['id']}:{second['id']}",
                        "source": first["id"],
                        "target": second["id"],
                        "predicate": "near",
                        "directed": False,
                        "reference_frame": "odom",
                        "method": {"name": "xy_aabb_min_distance", "threshold_m": self.args.near_distance},
                        "evidence": {"distance_m": round(distance, 4)},
                    })

        graph = {
            "schema_version": "0.1.0",
            "graph_id": self.output.name,
            "created_at_ns": time.time_ns(),
            "conventions": {"global_frame": "odom", "length_unit": "m", "angle_unit": "rad", "time_unit": "ns"},
            "source": {"bag_name": Path(self.args.bag).parent.name, "calibration_uri": "calib.yaml"},
            "pipeline": {
                "name": "chair_bag_builder",
                "version": "0.1.0",
                "stride": self.args.stride,
                "confidence": self.args.confidence,
                "association_distance_m": self.args.association_distance,
                "min_observations": self.args.min_observations,
            },
            "objects": objects,
            "edges": edges,
        }
        atomic_json_write(self.output / "scene_graph.json", graph)
        save_top_down_plot(self.output / "scene_graph.png", objects, edges)
        with (self.output / "observations.jsonl").open("w", encoding="utf-8") as stream:
            for observation in self.observations:
                stream.write(json.dumps(observation, ensure_ascii=False, allow_nan=False) + "\n")
        print(f"saved {len(objects)} chairs, {len(edges)} edges, {len(self.observations)} observations to {self.output}")


def parse_args():
    parser = argparse.ArgumentParser(description="Build a simple chair scene graph from an Odin1 rosbag")
    parser.add_argument("bag")
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--weights", default=str(Path.home() / "yolo11s-seg.pt"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=-1)
    parser.add_argument("--image-size", type=int, default=1280)
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--association-distance", type=float, default=0.8)
    parser.add_argument("--min-observations", type=int, default=2)
    parser.add_argument("--near-distance", type=float, default=0.6)
    parser.add_argument("--include-tentative", action="store_true")
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    rclpy.init()
    try:
        ChairGraphBuilder(args).run()
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    main()

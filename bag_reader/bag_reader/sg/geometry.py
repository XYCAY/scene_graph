"""几何工具：FishPoly 投影、稀疏点云遮挡判断、掩码升三维、体素与包围盒。"""
import math

import cv2
import numpy as np


def quaternion_matrix(x, y, z, w):
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def transform_matrix(transform):
    t = transform.translation
    r = transform.rotation
    matrix = np.eye(4)
    matrix[:3, :3] = quaternion_matrix(r.x, r.y, r.z, r.w)
    matrix[:3, 3] = [t.x, t.y, t.z]
    return matrix


def apply_transform(T, points):
    return points @ T[:3, :3].T + T[:3, 3]


def project_fishpoly(points_camera, calib):
    """FishPoly 模型投影。返回 (u, v, valid)；valid 为输入点的布尔掩码，u/v 与 points_camera[valid] 对齐，图像外为 -1。"""
    norms = np.linalg.norm(points_camera, axis=1)
    valid = (points_camera[:, 2] > 0.05) & (norms > 0.05)
    points = points_camera[valid]
    norms = norms[valid]
    if len(points) == 0:
        return np.empty(0, np.int32), np.empty(0, np.int32), valid
    theta = np.arccos(np.clip(points[:, 2] / norms, -1.0, 1.0))
    theta_d = theta * (1 + theta * (calib["k2"] + theta * (calib["k3"] + theta * (
        calib["k4"] + theta * (calib["k5"] + theta * (calib["k6"] + theta * calib["k7"]))))))
    radius = np.linalg.norm(points[:, :2], axis=1)
    scale = np.divide(theta_d, radius, out=np.zeros_like(theta_d), where=radius > 1e-8)
    xd = points[:, 0] * scale
    yd = points[:, 1] * scale
    u = np.rint(calib["A11"] * xd + calib["A12"] * yd + calib["u0"]).astype(np.int32)
    v = np.rint(calib["A22"] * yd + calib["v0"]).astype(np.int32)
    inside = (u >= 0) & (u < calib["image_width"]) & (v >= 0) & (v < calib["image_height"])
    u[~inside] = -1
    v[~inside] = -1
    return u, v, valid


class ProjectedCloud:
    """一帧中投影到图像的可见点。"""

    def __init__(self, points_odom, T_camera_odom, calib, image_shape, cfg):
        points_camera = apply_transform(T_camera_odom, points_odom)
        u, v, valid = project_fishpoly(points_camera, calib)
        points_camera = points_camera[valid]
        points_odom = points_odom[valid]
        inside = u >= 0
        depth = points_camera[:, 2]
        inside &= depth <= cfg["max_depth_m"]
        u, v = u[inside], v[inside]
        self.points_odom = points_odom[inside]
        self.depth = depth[inside]
        height, width = image_shape
        # 逐像素最近深度，再用窗口最小值近似稀疏点云的表面遮挡
        zbuf = np.full((height, width), np.inf, dtype=np.float32)
        np.minimum.at(zbuf, (v, u), self.depth.astype(np.float32))
        window = int(cfg["occlusion_window_px"])
        if window > 1:
            big = np.float32(1e6)
            zfinite = np.where(np.isfinite(zbuf), zbuf, big)
            zmin = cv2.erode(zfinite, np.ones((window, window), np.uint8))
        else:
            zmin = zbuf
        tolerance = cfg["occlusion_tolerance_m"] + cfg["occlusion_tolerance_ratio"] * self.depth
        visible = self.depth <= zmin[v, u] + tolerance
        self.u = u[visible]
        self.v = v[visible]
        self.points_odom = self.points_odom[visible]
        self.depth = self.depth[visible]
        self.total_in_image = int(len(visible))

    def select(self, mask):
        hit = mask[self.v, self.u]
        return self.points_odom[hit], self.depth[hit], self.u[hit], self.v[hit]


def erode_mask(mask, pixels):
    if pixels <= 0:
        return mask
    kernel = np.ones((2 * pixels + 1, 2 * pixels + 1), np.uint8)
    return cv2.erode(mask.astype(np.uint8), kernel).astype(bool)


def largest_cluster(points, eps, min_points):
    """三维 DBSCAN，保留最大簇（剔除背景渗漏点）。"""
    if len(points) < max(min_points, 3):
        return points
    try:
        import open3d as o3d
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points.astype(np.float64)))
        labels = np.asarray(cloud.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False))
    except Exception:
        return points
    keep = labels >= 0
    if not np.any(keep):
        return points[:0]
    best = np.bincount(labels[keep]).argmax()
    return points[labels == best]


def voxel_keys(points, voxel):
    return np.floor(points / voxel).astype(np.int64)


def voxel_downsample(points, voxel):
    if len(points) == 0:
        return points
    keys = voxel_keys(points, voxel)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    sums = np.zeros((inverse.max() + 1, 3))
    np.add.at(sums, inverse, points)
    counts = np.bincount(inverse)
    return (sums / counts[:, None]).astype(np.float32)


class VoxelSet:
    """带观测计数的体素点集，用于物体点云的多帧融合。"""

    def __init__(self, voxel):
        self.voxel = voxel
        self.keys = np.empty((0, 3), np.int64)
        self.sums = np.empty((0, 3), np.float64)
        self.counts = np.empty(0, np.int64)   # 体素内点数
        self.hits = np.empty(0, np.int64)     # 体素被多少次观测命中

    def __len__(self):
        return len(self.keys)

    def add(self, points):
        if len(points) == 0:
            return
        keys = voxel_keys(points, self.voxel)
        uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        sums = np.zeros((len(uniq), 3))
        np.add.at(sums, inverse, points)
        counts = np.bincount(inverse, minlength=len(uniq))
        hits = np.ones(len(uniq), np.int64)
        self._merge(uniq, sums, counts, hits)

    def merge(self, other):
        self._merge(other.keys, other.sums, other.counts, other.hits)

    def _merge(self, keys, sums, counts, hits):
        all_keys = np.concatenate([self.keys, keys])
        uniq, inverse = np.unique(all_keys, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        new_sums = np.zeros((len(uniq), 3))
        np.add.at(new_sums, inverse, np.concatenate([self.sums, sums]))
        self.counts = np.bincount(inverse, weights=np.concatenate([self.counts, counts]),
                                  minlength=len(uniq)).astype(np.int64)
        self.hits = np.bincount(inverse, weights=np.concatenate([self.hits, hits]),
                                minlength=len(uniq)).astype(np.int64)
        self.keys = uniq
        self.sums = new_sums

    def points(self, min_hits=1):
        keep = self.hits >= min_hits
        return (self.sums[keep] / self.counts[keep, None]).astype(np.float32)

    def prune(self, max_points):
        """点数过多时只保留命中次数最多的体素。"""
        if len(self.keys) <= max_points:
            return
        order = np.argsort(-self.hits, kind="stable")[:max_points]
        self.keys, self.sums = self.keys[order], self.sums[order]
        self.counts, self.hits = self.counts[order], self.hits[order]


def overlap_ratio(points, tree, radius):
    """points 中在 tree 对应点集 radius 范围内有近邻的比例。"""
    if len(points) == 0 or tree is None:
        return 0.0
    distances, _ = tree.query(points, k=1, distance_upper_bound=radius)
    return float(np.mean(np.isfinite(distances)))


def gravity_obb(points):
    """重力对齐的有向包围盒：Z 竖直，XY 平面用 PCA 求主方向。"""
    xy = points[:, :2]
    center_xy = xy.mean(axis=0)
    if len(points) >= 3:
        cov = np.cov((xy - center_xy).T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        major = eigvecs[:, np.argmax(eigvals)]
        yaw = math.atan2(major[1], major[0])
    else:
        yaw = 0.0
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, s], [-s, c]])
    local = (xy - center_xy) @ rot.T
    lo = np.percentile(local, 1, axis=0)
    hi = np.percentile(local, 99, axis=0)
    mid_local = (lo + hi) / 2
    center = center_xy + mid_local @ rot
    z_lo, z_hi = np.percentile(points[:, 2], 1), np.percentile(points[:, 2], 99)
    # yaw 归一化到 (-pi/2, pi/2]
    if yaw > math.pi / 2:
        yaw -= math.pi
    elif yaw <= -math.pi / 2:
        yaw += math.pi
    return {
        "center": [float(center[0]), float(center[1]), float((z_lo + z_hi) / 2)],
        "size": [float(hi[0] - lo[0]), float(hi[1] - lo[1]), float(z_hi - z_lo)],
        "yaw": float(yaw),
    }


def obb_corners_xy(obb):
    cx, cy, _ = obb["center"]
    sx, sy, _ = obb["size"]
    c, s = math.cos(obb["yaw"]), math.sin(obb["yaw"])
    corners = []
    for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        lx, ly = dx * sx / 2, dy * sy / 2
        corners.append([cx + c * lx - s * ly, cy + s * lx + c * ly])
    return np.array(corners)


def aabb(points, low=1, high=99):
    lo = np.percentile(points, low, axis=0)
    hi = np.percentile(points, high, axis=0)
    return {"min": lo.tolist(), "max": hi.tolist()}

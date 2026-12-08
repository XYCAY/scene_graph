"""空间关系构建（near / on / left_of / right_of）与结构化语义查询接口。

方向参照系约定（observer_los，观察者视线参照系）：
- 全局坐标系满足右手系且 +Z 竖直向上（Odin1 odom 系）。
- 给定观察者位置 p_obs（默认取录制起始相机位置）与参照物体 B 的位置 p_B：
  水平视线前向单位向量 f = normalize((p_B - p_obs)_xy)，上向 u = (0, 0, 1)，
  左向单位向量 l = u × f = (-f_y, f_x)，右向 r = -l = (f_y, -f_x)。
- 对目标物体 A，令 Δ = (p_A - p_B)_xy：
  横向偏移 d_left = Δ · l，纵向偏移 d_depth = Δ · f。
  当 |d_left| ≥ min_lateral 且 |d_left| ≥ ratio * |d_depth| 时：
  d_left > 0 判定为 A left_of B；d_left < 0 判定为 A right_of B。
"""
import math

import numpy as np
from scipy.spatial import cKDTree


def distance_xy_aabb(first, second):
    a_min, a_max = np.array(first["min"]), np.array(first["max"])
    b_min, b_max = np.array(second["min"]), np.array(second["max"])
    dx = max(float(a_min[0] - b_max[0]), float(b_min[0] - a_max[0]), 0.0)
    dy = max(float(a_min[1] - b_max[1]), float(b_min[1] - a_max[1]), 0.0)
    return math.hypot(dx, dy)


def obb_footprint_overlap_xy(pts_target, anchor_obb, margin=0.05):
    """计算目标物体 XY 点落入参照物体旋转 OBB 水平投影矩形内的比例（用于度量推入桌下等嵌入程度）。"""
    if len(pts_target) == 0:
        return 0.0
    cx, cy, _ = anchor_obb["center"]
    sx, sy, _ = anchor_obb["size"]
    yaw = anchor_obb["yaw"]
    c, s = math.cos(yaw), math.sin(yaw)
    dx = pts_target[:, 0] - cx
    dy = pts_target[:, 1] - cy
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    inside = (np.abs(lx) <= sx / 2.0 + margin) & (np.abs(ly) <= sy / 2.0 + margin)
    return float(np.mean(inside))


def surface_distance_xy(pts_a, tree_a_xy, pts_b, first_aabb, second_aabb):
    if len(pts_a) == 0 or len(pts_b) == 0 or tree_a_xy is None:
        return distance_xy_aabb(first_aabb, second_aabb)
    dists, _ = tree_a_xy.query(pts_b[:, :2], k=1)
    return float(np.min(dists))


def los_axes_xy(observer_pos, ref_pos, fallback_yaw=0.0):
    dx = float(ref_pos[0] - observer_pos[0])
    dy = float(ref_pos[1] - observer_pos[1])
    norm = math.hypot(dx, dy)
    if norm >= 0.20:
        fx, fy = dx / norm, dy / norm
    else:
        fx, fy = math.cos(fallback_yaw), math.sin(fallback_yaw)
    lx, ly = -fy, fx
    return (fx, fy), (lx, ly)


def build_relations(objects, point_map, cfg, observer_pos=(0.0, 0.0, 0.0), observer_yaw=0.0):
    rcfg = cfg["relations"]
    global_frame = cfg["input"]["global_frame"]
    obs_pos = [round(float(v), 4) for v in observer_pos]

    trees_xy = {}
    z_stats = {}
    footprints = {}
    for obj in objects:
        oid = obj["id"]
        pts = point_map.get(oid, np.empty((0, 3), dtype=np.float32))
        trees_xy[oid] = cKDTree(pts[:, :2]) if len(pts) > 0 else None
        if len(pts) > 0:
            z_stats[oid] = (float(np.percentile(pts[:, 2], 5)), float(np.percentile(pts[:, 2], 95)))
        else:
            z_stats[oid] = (obj["geometry"]["aabb"]["min"][2], obj["geometry"]["aabb"]["max"][2])
        sx, sy, _ = obj["geometry"]["obb"]["size"]
        footprints[oid] = float(sx * sy)

    edges = []
    on_pairs = set()

    # 1. 支撑关系 on（有向：A on B，B 须为水平支撑家具类别）
    non_supported = {"table", "door", "whiteboard", "cabinet", "shelf"}
    support_surfaces = {"table", "cabinet", "shelf"}
    for a in objects:
        if a["semantic"]["label"] in non_supported:
            continue
        aid = a["id"]
        pts_a = point_map.get(aid, np.empty((0, 3), dtype=np.float32))
        if len(pts_a) == 0:
            continue
        z_min_a, _ = z_stats[aid]
        pos_a = a["geometry"]["position"]

        for b in objects:
            if a["id"] == b["id"] or b["semantic"]["label"] not in support_surfaces:
                continue
            bid = b["id"]
            if footprints[bid] <= footprints[aid]:
                continue
            tree_b = trees_xy[bid]
            if tree_b is None:
                continue
            z_min_b, z_max_b = z_stats[bid]
            pos_b = b["geometry"]["position"]
            # 被支撑物体底部应明显高于支撑物体底部（排除同处地面的相邻物体）
            if z_min_a <= z_min_b + 0.22 or pos_a[2] <= pos_b[2] + 0.05:
                continue
            z_gap = abs(z_min_a - z_max_b)
            if z_gap > rcfg["on_vertical_tolerance_m"]:
                continue
            # 桌面边缘显示器等会遮挡自身正下方桌面点云，结合 0.22m 邻域点云支撑与 OBB 水平投影共同判定
            dists_xy, _ = tree_b.query(pts_a[:, :2], k=1, distance_upper_bound=0.22)
            pt_support = float(np.mean(np.isfinite(dists_xy)))
            obb_support = obb_footprint_overlap_xy(pts_a, b["geometry"]["obb"], margin=0.18)
            xy_overlap = max(pt_support, obb_support)
            if xy_overlap < rcfg["on_min_xy_overlap"]:
                continue

            on_pairs.add((aid, bid))
            on_pairs.add((bid, aid))
            edges.append({
                "id": f"on:{aid}:{bid}",
                "source": aid,
                "target": bid,
                "predicate": "on",
                "directed": True,
                "reference_frame": f"{global_frame}_gravity_z",
                "method": {
                    "name": "vertical_contact_and_xy_support",
                    "vertical_tolerance_m": rcfg["on_vertical_tolerance_m"],
                    "min_xy_overlap": rcfg["on_min_xy_overlap"],
                },
                "evidence": {
                    "vertical_gap_m": round(z_gap, 4),
                    "xy_support_overlap": round(xy_overlap, 4),
                    "source_bottom_z": round(z_min_a, 4),
                    "target_top_z": round(z_max_b, 4),
                },
            })

    # 2. 邻近关系 near（无向）与视线方向关系 left_of / right_of（有向）
    pair_distances = {}
    for i, first in enumerate(objects):
        fid = first["id"]
        pts_f = point_map.get(fid, np.empty((0, 3), dtype=np.float32))
        for second in objects[i + 1:]:
            sid = second["id"]
            pts_s = point_map.get(sid, np.empty((0, 3), dtype=np.float32))
            surf_d = surface_distance_xy(pts_f, trees_xy[fid], pts_s,
                                         first["geometry"]["aabb"], second["geometry"]["aabb"])
            aabb_d = distance_xy_aabb(first["geometry"]["aabb"], second["geometry"]["aabb"])
            center_d = math.hypot(
                first["geometry"]["position"][0] - second["geometry"]["position"][0],
                first["geometry"]["position"][1] - second["geometry"]["position"][1],
            )
            pair_distances[(fid, sid)] = (surf_d, aabb_d, center_d)
            pair_distances[(sid, fid)] = (surf_d, aabb_d, center_d)

            if (fid, sid) not in on_pairs and surf_d <= rcfg["near_distance_m"]:
                edges.append({
                    "id": f"near:{fid}:{sid}",
                    "source": fid,
                    "target": sid,
                    "predicate": "near",
                    "directed": False,
                    "reference_frame": global_frame,
                    "method": {
                        "name": "xy_pointcloud_surface_min_distance",
                        "threshold_m": rcfg["near_distance_m"],
                    },
                    "evidence": {
                        "distance_m": round(surf_d, 4),
                        "aabb_xy_distance_m": round(aabb_d, 4),
                        "center_xy_distance_m": round(center_d, 4),
                    },
                })

    if rcfg.get("include_directional", True):
        max_dir_d = rcfg.get("direction_max_distance_m", 2.2)
        min_lat = rcfg.get("direction_min_lateral_m", 0.25)
        lat_ratio = rcfg.get("direction_lateral_ratio", 0.50)
        for a in objects:
            aid = a["id"]
            pos_a = a["geometry"]["position"]
            for b in objects:
                bid = b["id"]
                if aid == bid or (aid, bid) in on_pairs:
                    continue
                surf_d, _, center_d = pair_distances[(aid, bid)]
                if surf_d > max_dir_d:
                    continue
                pos_b = b["geometry"]["position"]
                (fx, fy), (lx, ly) = los_axes_xy(obs_pos, pos_b, observer_yaw)
                dx, dy = pos_a[0] - pos_b[0], pos_a[1] - pos_b[1]
                d_left = dx * lx + dy * ly
                d_depth = dx * fx + dy * fy
                if abs(d_left) < min_lat or abs(d_left) < lat_ratio * abs(d_depth):
                    continue
                predicate = "left_of" if d_left > 0 else "right_of"
                edges.append({
                    "id": f"{predicate}:{aid}:{bid}",
                    "source": aid,
                    "target": bid,
                    "predicate": predicate,
                    "directed": True,
                    "reference_frame": "observer_los",
                    "method": {
                        "name": "observer_line_of_sight_lateral_projection",
                        "max_surface_distance_m": max_dir_d,
                        "min_lateral_m": min_lat,
                        "lateral_to_depth_ratio": lat_ratio,
                    },
                    "evidence": {
                        "lateral_offset_m": round(abs(d_left), 4),
                        "signed_left_m": round(d_left, 4),
                        "depth_offset_m": round(d_depth, 4),
                        "surface_distance_m": round(surf_d, 4),
                        "center_xy_distance_m": round(center_d, 4),
                        "observer_position_odom": obs_pos,
                    },
                })

    return edges


def rank_neighbors_to_class(objects, point_map, target_label="chair", anchor_label="table"):
    """按点云 XY 表面最小距离对“靠近某类物体的目标类别实例”排序（如：桌子旁边的椅子）。"""
    targets = [o for o in objects if o["semantic"]["label"] == target_label]
    anchors = [o for o in objects if o["semantic"]["label"] == anchor_label]
    if not targets or not anchors:
        return []

    anchor_trees = {}
    for anc in anchors:
        pts = point_map.get(anc["id"], np.empty((0, 3), dtype=np.float32))
        anchor_trees[anc["id"]] = (pts, cKDTree(pts[:, :2]) if len(pts) > 0 else None)

    ranked = []
    for tgt in targets:
        pts_t = point_map.get(tgt["id"], np.empty((0, 3), dtype=np.float32))
        best = None
        for anc in anchors:
            pts_a, tree_a = anchor_trees[anc["id"]]
            surf_d = surface_distance_xy(pts_a, tree_a, pts_t, anc["geometry"]["aabb"], tgt["geometry"]["aabb"])
            aabb_d = distance_xy_aabb(anc["geometry"]["aabb"], tgt["geometry"]["aabb"])
            obb_ov = obb_footprint_overlap_xy(pts_t, anc["geometry"]["obb"], margin=0.05)
            center_d = math.hypot(
                tgt["geometry"]["position"][0] - anc["geometry"]["position"][0],
                tgt["geometry"]["position"][1] - anc["geometry"]["position"][1],
            )
            cand = {
                "target_id": tgt["id"],
                "target_name": tgt.get("name", tgt["id"]),
                "target_color": tgt.get("attributes", {}).get("color", "unknown"),
                "target_observations": tgt["tracking"]["observation_count"],
                "anchor_id": anc["id"],
                "anchor_name": anc.get("name", anc["id"]),
                "surface_distance_m": round(surf_d, 4),
                "footprint_overlap": round(obb_ov, 4),
                "aabb_xy_distance_m": round(aabb_d, 4),
                "center_xy_distance_m": round(center_d, 4),
            }
            if best is None or (
                round(cand["surface_distance_m"], 2),
                -cand["footprint_overlap"],
                cand["surface_distance_m"],
            ) < (
                round(best["surface_distance_m"], 2),
                -best["footprint_overlap"],
                best["surface_distance_m"],
            ):
                best = cand
        if best is not None:
            ranked.append(best)
    ranked.sort(
        key=lambda item: (
            0 if item["surface_distance_m"] <= 0.03 else 1,
            -round(item["footprint_overlap"], 2) if item["surface_distance_m"] <= 0.03 else 0.0,
            item["surface_distance_m"],
            item["aabb_xy_distance_m"],
            -item["target_observations"],
        )
    )
    return ranked


def compute_semantic_nav_goal(
    objects,
    point_map=None,
    target_label="chair",
    color=None,
    near_label=None,
    side="front",
    distance_m=1.0,
    observer_pos=(0.0, 0.0, 0.0),
    observer_yaw=0.0,
):
    """计算诸如“走到白色椅子右侧 1 米”的目标节点与导航坐标点。"""
    candidates = [o for o in objects if o["semantic"]["label"] == target_label]
    if color:
        colored = [o for o in candidates if o.get("attributes", {}).get("color") == color]
        if colored:
            candidates = colored
    if not candidates:
        return None

    if near_label and point_map is not None:
        ranked = rank_neighbors_to_class(candidates + [o for o in objects if o["semantic"]["label"] == near_label],
                                         point_map, target_label=target_label, anchor_label=near_label)
        if ranked:
            by_id = {o["id"]: o for o in candidates}
            chosen = by_id[ranked[0]["target_id"]]
        else:
            chosen = max(candidates, key=lambda o: o["tracking"]["observation_count"])
    else:
        # 优先选择高观测稳定实例中距离观察者较近者
        chosen = sorted(
            candidates,
            key=lambda o: (
                0 if o["tracking"]["observation_count"] >= 5 else 1,
                math.hypot(o["geometry"]["position"][0] - observer_pos[0],
                           o["geometry"]["position"][1] - observer_pos[1]),
            ),
        )[0]

    ref_pos = chosen["geometry"]["position"]
    (fx, fy), (lx, ly) = los_axes_xy(observer_pos, ref_pos, observer_yaw)
    direction_vectors = {
        "left": (lx, ly),
        "right": (-lx, -ly),
        "front": (-fx, -fy),   # 观察者与目标之间（物体朝向观察者一侧）
        "behind": (fx, fy),
    }
    ux, uy = direction_vectors.get(side, (-fx, -fy))
    gx = ref_pos[0] + distance_m * ux
    gy = ref_pos[1] + distance_m * uy
    gz = chosen["geometry"]["aabb"]["min"][2]
    goal_yaw = math.atan2(ref_pos[1] - gy, ref_pos[0] - gx)  # 到达后朝向目标物体
    return {
        "matched_object_id": chosen["id"],
        "matched_object_name": chosen.get("name", chosen["id"]),
        "matched_label": chosen["semantic"]["label"],
        "matched_color": chosen.get("attributes", {}).get("color", "unknown"),
        "object_position_odom": ref_pos,
        "side": side,
        "offset_m": distance_m,
        "observer_position_odom": list(observer_pos),
        "goal_pose_odom": {
            "x": round(gx, 4),
            "y": round(gy, 4),
            "z_floor": round(gz, 4),
            "yaw_rad": round(goal_yaw, 4),
        },
    }

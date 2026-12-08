"""场景图导出：JSON、JSONL、PLY 点云、RViz Marker 清单、带点云底图的俯视图、实例缩略图拼图与中文质量报告。"""
from collections import Counter
import json
import math
import os
from pathlib import Path
import shutil
import time

import cv2
import numpy as np

from .geometry import obb_corners_xy
from .relations import compute_semantic_nav_goal, rank_neighbors_to_class


def atomic_json_write(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def write_ply_xyzrgb(path, points, colors_rgb):
    """写出标准 ASCII PLY 点云（CloudCompare / Open3D / MeshLab 直接打开）。"""
    n = len(points)
    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    lines = [header]
    for pt, col in zip(points, colors_rgb):
        lines.append(f"{pt[0]:.4f} {pt[1]:.4f} {pt[2]:.4f} {int(col[0])} {int(col[1])} {int(col[2])}\n")
    path.write_text("".join(lines), encoding="utf-8")


def draw_text_halo(img, text, org, scale=0.50, color=(20, 20, 20), thickness=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def save_top_down_plot(path, objects, edges, point_map, map_points, trajectory, cfg):
    if not objects and len(map_points) == 0:
        image = np.full((320, 640, 3), 255, dtype=np.uint8)
        cv2.putText(image, "No confirmed objects", (140, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
        cv2.imwrite(str(path), image)
        return

    anchor_xy = []
    floor_zs = []
    for obj in objects:
        anchor_xy.append(obj["geometry"]["aabb"]["min"][:2])
        anchor_xy.append(obj["geometry"]["aabb"]["max"][:2])
        floor_zs.append(obj["geometry"]["aabb"]["min"][2])
    for pose in trajectory:
        anchor_xy.append(pose["position"][:2])

    if anchor_xy:
        anchor_arr = np.array(anchor_xy, dtype=np.float64)
        lower = anchor_arr.min(axis=0) - 1.0
        upper = anchor_arr.max(axis=0) + 1.0
    else:
        lower = map_points[:, :2].min(axis=0) - 0.5
        upper = map_points[:, :2].max(axis=0) + 0.5

    span_x = max(3.0, float(upper[0] - lower[0]))
    span_y = max(3.0, float(upper[1] - lower[1]))
    scale = min(140.0, max(75.0, 1100.0 / max(span_x, span_y)))
    legend_w = 230
    plot_w = max(640, int(round(span_x * scale)))
    plot_h = max(520, int(round(span_y * scale)))
    image = np.full((plot_h, plot_w + legend_w, 3), 252, dtype=np.uint8)

    def to_px(xy):
        px = int(round((xy[0] - lower[0]) * scale))
        py = int(round(plot_h - (xy[1] - lower[1]) * scale))
        return px, py

    # 1. 绘制去天花板/地面的点云障碍切片底图
    if len(map_points) > 0:
        if floor_zs:
            floor_z = float(np.percentile(floor_zs, 15))
        elif trajectory:
            floor_z = float(trajectory[0]["position"][2]) - 1.15
        else:
            floor_z = float(np.percentile(map_points[:, 2], 5))
        z_keep = (map_points[:, 2] >= floor_z + 0.12) & (map_points[:, 2] <= floor_z + 1.95)
        xy_keep = (
            (map_points[:, 0] >= lower[0]) & (map_points[:, 0] <= upper[0]) &
            (map_points[:, 1] >= lower[1]) & (map_points[:, 1] <= upper[1])
        )
        bg = map_points[z_keep & xy_keep]
        if len(bg) > 0:
            bx = np.clip(np.rint((bg[:, 0] - lower[0]) * scale).astype(np.int32), 0, plot_w - 1)
            by = np.clip(np.rint(plot_h - (bg[:, 1] - lower[1]) * scale).astype(np.int32), 0, plot_h - 1)
            image[by, bx] = (208, 210, 212)

    # 2. 绘制米制坐标网格（1m 间距）
    for gx in range(math.ceil(lower[0]), math.floor(upper[0]) + 1):
        px, _ = to_px((gx, lower[1]))
        if 0 <= px < plot_w:
            cv2.line(image, (px, 0), (px, plot_h), (236, 236, 236), 1)
    for gy in range(math.ceil(lower[1]), math.floor(upper[1]) + 1):
        _, py = to_px((lower[0], gy))
        if 0 <= py < plot_h:
            cv2.line(image, (0, py), (plot_w, py), (236, 236, 236), 1)

    # 3. 绘制相机运动轨迹
    if len(trajectory) >= 2:
        traj_pts = [to_px(t["position"][:2]) for t in trajectory]
        for p1, p2 in zip(traj_pts[:-1], traj_pts[1:]):
            cv2.line(image, p1, p2, (150, 150, 150), 1, cv2.LINE_AA)
        cv2.circle(image, traj_pts[0], 5, (40, 160, 40), -1)
        draw_text_halo(image, "START", (traj_pts[0][0] + 6, traj_pts[0][1] + 4), 0.40, (30, 130, 30), 1)
        cv2.circle(image, traj_pts[-1], 4, (80, 80, 80), -1)

    def class_bgr(label):
        rgb = cfg["classes"].get(label, cfg["classes"]["default"])["color"]
        return (int(rgb[2]), int(rgb[1]), int(rgb[0]))

    # 4. 绘制融合后的物体三维体素点与有向包围盒 OBB
    for obj in objects:
        oid = obj["id"]
        bgr = class_bgr(obj["semantic"]["label"])
        pts = point_map.get(oid, np.empty((0, 3), dtype=np.float32))
        if len(pts) > 0:
            tint = tuple(int(0.55 * c + 0.45 * 255) for c in bgr)
            ox = np.clip(np.rint((pts[:, 0] - lower[0]) * scale).astype(np.int32), 0, plot_w - 1)
            oy = np.clip(np.rint(plot_h - (pts[:, 1] - lower[1]) * scale).astype(np.int32), 0, plot_h - 1)
            for x_i, y_i in zip(ox, oy):
                cv2.circle(image, (int(x_i), int(y_i)), 1, tint, -1)

        corners = obb_corners_xy(obj["geometry"]["obb"])
        poly = np.array([to_px(c) for c in corners], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(image, [poly], isClosed=True, color=bgr, thickness=2, lineType=cv2.LINE_AA)

    # 5. 绘制视角无关关系边（near / on）
    by_id = {obj["id"]: obj for obj in objects}
    for edge in edges:
        pred = edge["predicate"]
        if pred not in ("near", "on"):
            continue
        p1 = by_id[edge["source"]]["geometry"]["position"]
        p2 = by_id[edge["target"]]["geometry"]["position"]
        px1, px2 = to_px(p1), to_px(p2)
        if pred == "near":
            cv2.line(image, px1, px2, (40, 165, 40), 2, cv2.LINE_AA)
            mid = ((px1[0] + px2[0]) // 2, (px1[1] + px2[1]) // 2)
            draw_text_halo(image, f"{edge['evidence']['distance_m']:.2f}m", mid, 0.38, (20, 125, 20), 1)
        elif pred == "on":
            cv2.arrowedLine(image, px1, px2, (0, 120, 230), 2, cv2.LINE_AA, tipLength=0.18)
            mid = ((px1[0] + px2[0]) // 2, (px1[1] + px2[1]) // 2)
            draw_text_halo(image, "on", mid, 0.40, (0, 100, 210), 1)

    # 6. 绘制中心点与节点名称标签
    for obj in objects:
        bgr = class_bgr(obj["semantic"]["label"])
        cpx = to_px(obj["geometry"]["position"])
        cv2.circle(image, cpx, 4, bgr, -1)
        cv2.circle(image, cpx, 4, (255, 255, 255), 1)
        tag = f"{obj.get('name', obj['id'])}({obj['tracking']['observation_count']})"
        draw_text_halo(image, tag, (cpx[0] + 6, cpx[1] - 6), 0.44, bgr, 1)

    # 7. 右侧图例栏与比例尺
    cv2.line(image, (plot_w, 0), (plot_w, plot_h), (200, 200, 200), 1)
    lx = plot_w + 14
    ly = 28
    cv2.putText(image, f"Frame: {cfg['input']['global_frame']} (XY)", (lx, ly),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (30, 30, 30), 1, cv2.LINE_AA)
    ly += 24
    bar_len = int(round(1.0 * scale))
    cv2.line(image, (lx, ly), (min(plot_w + legend_w - 15, lx + bar_len), ly), (40, 40, 40), 2)
    cv2.putText(image, "1.0 m", (lx, ly + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 60, 60), 1, cv2.LINE_AA)
    ly += 36

    cls_counts = Counter(o["semantic"]["label"] for o in objects)
    cv2.putText(image, f"Objects ({len(objects)}):", (lx, ly),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 20), 1, cv2.LINE_AA)
    ly += 22
    for label, cnt in sorted(cls_counts.items()):
        bgr = class_bgr(label)
        cv2.rectangle(image, (lx, ly - 11), (lx + 14, ly + 3), bgr, -1)
        cv2.putText(image, f"{label}: {cnt}", (lx + 22, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (40, 40, 40), 1, cv2.LINE_AA)
        ly += 20

    ly += 12
    edge_counts = Counter(e["predicate"] for e in edges)
    cv2.putText(image, f"Relations ({len(edges)}):", (lx, ly),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 20), 1, cv2.LINE_AA)
    ly += 22
    for pred, cnt in sorted(edge_counts.items()):
        cv2.putText(image, f"{pred}: {cnt}", (lx + 6, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 60, 60), 1, cv2.LINE_AA)
        ly += 18

    cv2.imwrite(str(path), image)


def save_crops_and_gallery(output_dir, objects, crop_map, cfg):
    crops_dir = output_dir / "crops"
    crops_dir.mkdir(exist_ok=True)
    tiles = []
    tile_w, tile_h = 300, 260

    for obj in objects:
        oid = obj["id"]
        name = obj.get("name", oid)
        crop = crop_map.get(oid)
        if crop is not None:
            cv2.imwrite(str(crops_dir / f"{oid}_{name}.jpg"), crop)
            obj.setdefault("assets", {})["crop_uri"] = f"crops/{oid}_{name}.jpg"

        tile = np.full((tile_h, tile_w, 3), 245, dtype=np.uint8)
        rgb = cfg["classes"].get(obj["semantic"]["label"], cfg["classes"]["default"])["color"]
        bgr = (int(rgb[2]), int(rgb[1]), int(rgb[0]))
        cv2.rectangle(tile, (0, 0), (tile_w, 54), bgr, -1)

        title = f"{name} [{oid}]"
        sub1 = f"color:{obj['attributes']['color']} | obs:{obj['tracking']['observation_count']} | conf:{obj['semantic']['mean_confidence']:.2f}"
        sz = obj["geometry"]["obb"]["size"]
        pos = obj["geometry"]["position"]
        sub2 = f"OBB:{sz[0]:.2f}x{sz[1]:.2f}x{sz[2]:.2f}m @({pos[0]:.1f},{pos[1]:.1f})"
        cv2.putText(tile, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(tile, sub1, (8, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (245, 245, 245), 1, cv2.LINE_AA)
        cv2.putText(tile, sub2, (8, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (235, 235, 235), 1, cv2.LINE_AA)

        if crop is not None:
            ch, cw = crop.shape[:2]
            avail_h, avail_w = tile_h - 62, tile_w - 12
            s = min(avail_w / float(cw), avail_h / float(ch))
            nw, nh = max(1, int(cw * s)), max(1, int(ch * s))
            resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
            y0 = 58 + (avail_h - nh) // 2
            x0 = 6 + (avail_w - nw) // 2
            tile[y0:y0 + nh, x0:x0 + nw] = resized
        else:
            cv2.putText(tile, "No crop", (105, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 120, 120), 1)
        cv2.rectangle(tile, (0, 0), (tile_w - 1, tile_h - 1), (200, 200, 200), 1)
        tiles.append(tile)

    if not tiles:
        return
    cols = min(4, len(tiles))
    rows = math.ceil(len(tiles) / cols)
    blank = np.full((tile_h, tile_w, 3), 255, dtype=np.uint8)
    while len(tiles) < rows * cols:
        tiles.append(blank)
    row_imgs = [np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)]
    gallery = np.vstack(row_imgs)
    cv2.imwrite(str(output_dir / "gallery.jpg"), gallery)


def save_pointclouds(output_dir, objects, point_map, cfg):
    clouds_dir = output_dir / "clouds"
    clouds_dir.mkdir(exist_ok=True)
    all_pts = []
    all_cols = []
    for obj in objects:
        oid = obj["id"]
        pts = point_map.get(oid, np.empty((0, 3), dtype=np.float32))
        if len(pts) == 0:
            continue
        rgb = cfg["classes"].get(obj["semantic"]["label"], cfg["classes"]["default"])["color"]
        cols = np.tile(np.array(rgb, dtype=np.uint8), (len(pts), 1))
        rel_uri = f"clouds/{oid}.ply"
        write_ply_xyzrgb(output_dir / rel_uri, pts, cols)
        obj["geometry"]["pointcloud_uri"] = rel_uri
        all_pts.append(pts)
        all_cols.append(cols)
    if all_pts:
        write_ply_xyzrgb(
            clouds_dir / "scene_objects.ply",
            np.concatenate(all_pts, axis=0),
            np.concatenate(all_cols, axis=0),
        )


def build_rviz_markers(objects, edges, cfg):
    """生成可直接转换为 visualization_msgs/MarkerArray 的结构化描述文件。"""
    markers = []
    frame = cfg["input"]["global_frame"]
    for idx, obj in enumerate(objects, start=1):
        obb = obj["geometry"]["obb"]
        yaw = obb["yaw"]
        rgb = cfg["classes"].get(obj["semantic"]["label"], cfg["classes"]["default"])["color"]
        markers.append({
            "ns": "scene_objects_obb",
            "id": idx,
            "type": "CUBE",
            "frame_id": frame,
            "object_id": obj["id"],
            "name": obj.get("name", obj["id"]),
            "pose": {
                "position": obb["center"],
                "orientation_xyzw": [0.0, 0.0, round(math.sin(yaw / 2.0), 6), round(math.cos(yaw / 2.0), 6)],
            },
            "scale": obb["size"],
            "color_rgba": [round(rgb[0] / 255.0, 3), round(rgb[1] / 255.0, 3), round(rgb[2] / 255.0, 3), 0.35],
            "text": f"{obj.get('name', obj['id'])} ({obj['attributes']['color']})",
        })
    by_id = {o["id"]: o for o in objects}
    for idx, edge in enumerate(edges, start=1):
        if edge["predicate"] not in ("near", "on"):
            continue
        markers.append({
            "ns": f"relations_{edge['predicate']}",
            "id": idx,
            "type": "LINE_STRIP",
            "frame_id": frame,
            "edge_id": edge["id"],
            "points": [
                by_id[edge["source"]]["geometry"]["position"],
                by_id[edge["target"]]["geometry"]["position"],
            ],
            "predicate": edge["predicate"],
        })
    return {"frame_id": frame, "marker_count": len(markers), "markers": markers}


def write_report(output_dir, graph, point_map, source_stats, mapper_stats, elapsed_s):
    objects = graph["objects"]
    edges = graph["edges"]
    cls_counts = Counter(o["semantic"]["label"] for o in objects)
    rel_counts = Counter(e["predicate"] for e in edges)

    lines = [
        f"# 场景图自动构建报告：`{graph['source']['bag_name']}`",
        "",
        "## 1. 运行概况",
        "",
        f"- **全局坐标系**：`{graph['conventions']['global_frame']}`（右手系，`+Z` 竖直向上）",
        f"- **方向关系参照系**：`{graph['conventions']['direction_reference']['type']}`，起始观察者坐标 `{graph['conventions']['direction_reference']['observer_position_odom']}`",
        f"- **处理耗时**：`{elapsed_s:.1f} s`",
        f"- **输入帧统计**：总图像 `{source_stats['images']}` 帧，抽样 `{source_stats['selected']}` 帧，成功对齐 `{source_stats['frames']}` 帧（TF 失败 `{source_stats['tf_failures']}`，未配对 `{source_stats['unpaired']}`）",
        f"- **检测与三维观测**：原始命中 `{mapper_stats.get('det_raw', 0)}`，置信度过滤 `{mapper_stats.get('det_low_conf', 0)}`，重复掩码抑制 `{mapper_stats.get('det_duplicate', 0)}`，有效三维观测 `{mapper_stats.get('valid_observations', 0)}`",
        f"- **几何剔除统计**：投影点不足 `{mapper_stats.get('rej_few_projected_points', 0)}`，聚类稀疏 `{mapper_stats.get('rej_dbscan_sparse', 0)}`，尺寸越界 `{mapper_stats.get('rej_extent_too_large', 0)}`，高度不足 `{mapper_stats.get('rej_height_too_small', 0)}`，后处理合并 `{mapper_stats.get('post_merged_nodes', 0)}` 次",
        f"- **最终确认物体**：**{len(objects)}** 个（{', '.join(f'{k}: {v}' for k, v in sorted(cls_counts.items())) or '无'}）",
        f"- **最终空间关系**：**{len(edges)}** 条（{', '.join(f'{k}: {v}' for k, v in sorted(rel_counts.items())) or '无'}）",
        "",
        "## 2. 物体节点清单",
        "",
        "| 名称 | ID | 类别 | 主色 | 观测数 | 均值置信度 | 位置 XYZ (m) | OBB 长×宽×高 (m) | 体素数 | 多帧命中率 | 位置波动 std (m) |",
        "| --- | --- | --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: |",
    ]
    for obj in objects:
        pos = obj["geometry"]["position"]
        sz = obj["geometry"]["obb"]["size"]
        q = obj["geometry"]["quality"]
        lines.append(
            f"| `{obj['name']}` | `{obj['id']}` | `{obj['semantic']['label']}` | `{obj['attributes']['color']}` | "
            f"{obj['tracking']['observation_count']} | {obj['semantic']['mean_confidence']:.2f} | "
            f"`({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f})` | `{sz[0]:.2f}×{sz[1]:.2f}×{sz[2]:.2f}` | "
            f"{q['voxel_count']} | {q['multi_hit_ratio']:.2f} | {q['observation_position_std_m']:.3f} |"
        )

    by_id = {o["id"]: o for o in objects}
    view_invariant_edges = [e for e in edges if e["predicate"] in ("near", "on")]
    lines.extend(["", "## 3. 核心几何关系（`near` / `on`）", ""])
    if view_invariant_edges:
        lines.extend([
            "| 关系 | 起点 | 终点 | 关键数值证据 |",
            "| --- | --- | --- | --- |",
        ])
        for e in view_invariant_edges:
            s_name = f"{by_id[e['source']]['name']} ({e['source']})"
            t_name = f"{by_id[e['target']]['name']} ({e['target']})"
            if e["predicate"] == "near":
                ev = f"表面间距 `{e['evidence']['distance_m']:.3f} m`（AABB `{e['evidence']['aabb_xy_distance_m']:.3f} m`）"
            else:
                ev = f"垂向间隙 `{e['evidence']['vertical_gap_m']:.3f} m`，水平重叠 `{e['evidence']['xy_support_overlap']:.2f}`"
            lines.append(f"| `{e['predicate']}` | `{s_name}` | `{t_name}` | {ev} |")
    else:
        lines.append("- 当前阈值下无 `near` 或 `on` 关系。")

    dir_edges = [e for e in edges if e["predicate"] in ("left_of", "right_of")]
    lines.extend(["", f"## 4. 观察者视线方向关系样例（共 {len(dir_edges)} 条，展示前 12 条）", ""])
    if dir_edges:
        lines.extend([
            "| 关系 | 目标物体 A | 参照物体 B | 横向偏移 (m) | 纵向偏移 (m) | 表面间距 (m) |",
            "| --- | --- | --- | ---: | ---: | ---: |",
        ])
        for e in dir_edges[:12]:
            s_name = f"{by_id[e['source']]['name']}"
            t_name = f"{by_id[e['target']]['name']}"
            ev = e["evidence"]
            lines.append(
                f"| `{e['predicate']}` | `{s_name}` | `{t_name}` | "
                f"{ev['signed_left_m']:+.3f} | {ev['depth_offset_m']:+.3f} | {ev['surface_distance_m']:.3f} |"
            )

    # 自动语义查询校验：若同时存在 table 与 chair，输出“桌子旁边的椅子”距离排序
    chair_table_rank = rank_neighbors_to_class(objects, point_map, target_label="chair", anchor_label="table")
    if chair_table_rank:
        lines.extend([
            "",
            "## 5. 自动查询校验：“桌子旁边的椅子”",
            "",
            f"- **最近命中答案**：**`{chair_table_rank[0]['target_name']}`**（`{chair_table_rank[0]['target_id']}`），距 `{chair_table_rank[0]['anchor_name']}` 点云表面最小距离 **`{chair_table_rank[0]['surface_distance_m']:.3f} m`**（桌下水平嵌入重叠率 `{chair_table_rank[0]['footprint_overlap']:.2f}`）",
            "",
            "| 排名 | 椅子节点 | 颜色 | 观测数 | 最近桌子 | 点云表面间距 (m) | 桌下重叠率 | AABB 间距 (m) | 中心距离 (m) |",
            "| ---: | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |",
        ])
        for rank_idx, item in enumerate(chair_table_rank, start=1):
            lines.append(
                f"| {rank_idx} | `{item['target_name']} ({item['target_id']})` | `{item['target_color']}` | "
                f"{item['target_observations']} | `{item['anchor_name']}` | "
                f"{item['surface_distance_m']:.3f} | {item['footprint_overlap']:.2f} | "
                f"{item['aabb_xy_distance_m']:.3f} | {item['center_xy_distance_m']:.3f} |"
            )

    obs_origin = graph["conventions"]["direction_reference"]["observer_position_odom"]
    obs_yaw = graph["conventions"]["direction_reference"]["observer_forward_yaw_rad"]
    has_black_chair = any(
        o["semantic"]["label"] == "chair" and o.get("attributes", {}).get("color") == "black"
        for o in objects
    )
    demo_color = "black" if has_black_chair else None
    demo_desc = "走到黑色椅子右侧 1.0 米" if has_black_chair else "走到椅子右侧 1.0 米"
    nav_demo = compute_semantic_nav_goal(
        objects, point_map=point_map, target_label="chair", color=demo_color, side="right", distance_m=1.0,
        observer_pos=obs_origin, observer_yaw=obs_yaw,
    )
    if nav_demo:
        gp = nav_demo["goal_pose_odom"]
        lines.extend([
            "",
            f"## 6. 语义导航目标点解算示例（“{demo_desc}”）",
            "",
            f"- 匹配节点：`{nav_demo['matched_object_name']}`（`{nav_demo['matched_object_id']}`，颜色 `{nav_demo['matched_color']}`）",
            f"- 解算目标位姿（`{graph['conventions']['global_frame']}`）：`x={gp['x']:.3f} m, y={gp['y']:.3f} m, yaw={gp['yaw_rad']:.3f} rad`",
        ])

    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_all(
    output_dir,
    bag_path,
    calib_path,
    cfg,
    objects,
    edges,
    observations,
    point_map,
    crop_map,
    map_points,
    trajectory,
    source_stats,
    mapper_stats,
    elapsed_s,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(calib_path, output_dir / "calib.yaml")

    save_pointclouds(output_dir, objects, point_map, cfg)
    save_crops_and_gallery(output_dir, objects, crop_map, cfg)

    if trajectory:
        obs_origin = [round(v, 4) for v in trajectory[0]["position"]]
        obs_yaw = round(trajectory[0]["forward_yaw"], 4)
    else:
        obs_origin = [0.0, 0.0, 0.0]
        obs_yaw = 0.0

    cls_counts = dict(sorted(Counter(o["semantic"]["label"] for o in objects).items()))
    rel_counts = dict(sorted(Counter(e["predicate"] for e in edges).items()))
    chair_near_table = rank_neighbors_to_class(objects, point_map, "chair", "table")

    graph = {
        "schema_version": "0.2.0",
        "graph_id": output_dir.name,
        "created_at_ns": time.time_ns(),
        "conventions": {
            "global_frame": cfg["input"]["global_frame"],
            "gravity_axis": "+Z",
            "length_unit": "m",
            "angle_unit": "rad",
            "time_unit": "ns",
            "direction_reference": {
                "type": "observer_los",
                "description": "观察者指向参照物体的水平视线为前向(+f)，+Z 为上向(+u)，左向 l = u × f，右向 r = -l",
                "observer_position_odom": obs_origin,
                "observer_forward_yaw_rad": obs_yaw,
            },
        },
        "source": {
            "bag_path": str(bag_path),
            "bag_name": Path(bag_path).parent.name if Path(bag_path).name == "bag" else Path(bag_path).name,
            "calibration_uri": "calib.yaml",
            "input_stats": source_stats,
        },
        "pipeline": {
            "name": "odin1_scene_graph_v2",
            "version": "0.2.0",
            "elapsed_s": round(elapsed_s, 2),
            "mapper_stats": dict(mapper_stats),
            "config": cfg,
        },
        "summary": {
            "object_count": len(objects),
            "class_counts": cls_counts,
            "edge_count": len(edges),
            "relation_counts": rel_counts,
            "nearest_chair_to_table": chair_near_table[0] if chair_near_table else None,
        },
        "objects": objects,
        "edges": edges,
    }

    atomic_json_write(output_dir / "scene_graph.json", graph)
    atomic_json_write(output_dir / "markers.json", build_rviz_markers(objects, edges, cfg))
    with (output_dir / "observations.jsonl").open("w", encoding="utf-8") as stream:
        for obs in observations:
            stream.write(json.dumps(obs, ensure_ascii=False, allow_nan=False) + "\n")

    save_top_down_plot(output_dir / "scene_graph.png", objects, edges, point_map, map_points, trajectory, cfg)
    write_report(output_dir, graph, point_map, source_stats, mapper_stats, elapsed_s)
    return graph

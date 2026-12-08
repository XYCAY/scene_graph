"""命令行入口：单包自动建图 (scene_graph)、多场景批处理 (batch_graph) 与语义查询 (query_graph)。"""
import argparse
import gc
import json
import os
from pathlib import Path
import time

import numpy as np
import rclpy
import yaml

from .config import load_config
from .detector import DetectorSet, expand
from .export import atomic_json_write, export_all
from .mapper import SceneGraphMapper
from .relations import build_relations, compute_semantic_nav_goal, rank_neighbors_to_class
from .source import BagSource


def resolve_bag_path(raw_path):
    p = Path(expand(raw_path)).resolve()
    if (p / "metadata.yaml").exists():
        return p
    if (p / "bag" / "metadata.yaml").exists():
        return p / "bag"
    raise FileNotFoundError(f"未找到有效 rosbag2 (缺少 metadata.yaml): {p}")


def resolve_calibration_path(cfg, bag_path, cli_calib=None):
    candidates = []
    if cli_calib:
        candidates.append(Path(expand(cli_calib)))
    candidates.append(Path(expand(cfg["input"]["calibration"])))
    candidates.append(bag_path.parent / "calib.yaml")
    candidates.append(bag_path.parent / "chair_graph_final" / "calib.yaml")
    for c in candidates:
        if c.exists():
            return c.resolve()
    raise FileNotFoundError(f"未找到相机标定文件 calib.yaml，已尝试: {[str(c) for c in candidates]}")


def run_single_bag(bag_input, cfg, detector=None, output_dir=None, cli_calib=None, include_tentative=False):
    t0 = time.time()
    bag_path = resolve_bag_path(bag_input)
    scene_dir = bag_path.parent if bag_path.name == "bag" else bag_path
    if output_dir is None:
        out_path = scene_dir / cfg["output"]["dirname"]
    else:
        out_path = Path(expand(output_dir)).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    calib_path = resolve_calibration_path(cfg, bag_path, cli_calib)
    calib = yaml.safe_load(calib_path.read_text(encoding="utf-8"))["cam_0"]

    print(f"\n========== [scene_graph v0.2] {scene_dir.name} ==========", flush=True)
    print(f"[config] bag={bag_path}", flush=True)
    print(f"[config] calib={calib_path}", flush=True)
    print(f"[config] output={out_path} | stride={cfg['input']['stride']} | window={cfg['input']['cloud_window']}", flush=True)

    if detector is None:
        detector = DetectorSet(cfg["detectors"], cfg["classes"], cfg["detection"])

    cfg["input"]["map_voxel_m"] = cfg["output"].get("map_voxel_m", 0.05)
    source = BagSource(bag_path, cfg["input"])
    mapper = SceneGraphMapper(cfg, calib, detector)

    debug_dir = None
    if cfg["output"].get("save_debug_frames", False):
        debug_dir = out_path / "debug"
        debug_dir.mkdir(exist_ok=True)

    for frame in source.frames():
        mapper.process_frame(frame, debug_dir=debug_dir)

    objects, point_map, crop_map = mapper.finalize(include_tentative=include_tentative)
    if source.trajectory:
        obs_pos = source.trajectory[0]["position"]
        obs_yaw = source.trajectory[0]["forward_yaw"]
    else:
        obs_pos = [0.0, 0.0, 0.0]
        obs_yaw = 0.0

    edges = build_relations(objects, point_map, cfg, observer_pos=obs_pos, observer_yaw=obs_yaw)
    elapsed = time.time() - t0
    graph = export_all(
        output_dir=out_path,
        bag_path=bag_path,
        calib_path=calib_path,
        cfg=cfg,
        objects=objects,
        edges=edges,
        observations=mapper.observations,
        point_map=point_map,
        crop_map=crop_map,
        map_points=source.map_points(),
        trajectory=source.trajectory,
        source_stats=source.stats,
        mapper_stats=mapper.stats,
        elapsed_s=elapsed,
    )
    print(
        f"[done] {scene_dir.name}: {len(objects)} objects {graph['summary']['class_counts']}, "
        f"{len(edges)} edges {graph['summary']['relation_counts']} in {elapsed:.1f}s -> {out_path}",
        flush=True,
    )
    return graph, out_path


def build_main():
    parser = argparse.ArgumentParser(description="Odin1 多类别三维场景图自动构建 (v0.2)")
    parser.add_argument("bag", help="rosbag 目录或其父场景目录 (如 ~/bags/20261127_demo_layout_a)")
    parser.add_argument("--output", default=None, help="输出目录 (默认: <场景目录>/scene_graph_v2)")
    parser.add_argument("--calibration", default=None, help="FishPoly 标定文件 calib.yaml 路径")
    parser.add_argument("--config", default=None, help="自定义配置 YAML 路径")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="覆盖配置项，如 --set input.stride=10")
    parser.add_argument("--stride", type=int, default=None, help="图像抽帧步长覆盖")
    parser.add_argument("--start", type=int, default=None, help="起始图像序号")
    parser.add_argument("--end", type=int, default=None, help="结束图像序号 (-1 表示到末尾)")
    parser.add_argument("--include-tentative", action="store_true", help="包含未达最小观测次数的候选节点")
    parser.add_argument("--debug", action="store_true", help="保存逐帧投影与检测调试图")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    if args.stride is not None:
        cfg["input"]["stride"] = args.stride
    if args.start is not None:
        cfg["input"]["start"] = args.start
    if args.end is not None:
        cfg["input"]["end"] = args.end
    if args.debug:
        cfg["output"]["save_debug_frames"] = True

    rclpy.init()
    try:
        run_single_bag(
            args.bag,
            cfg,
            output_dir=args.output,
            cli_calib=args.calibration,
            include_tentative=args.include_tentative,
        )
    finally:
        rclpy.shutdown()


def discover_bags(root_dir, include_dropouts=False):
    root = Path(expand(root_dir)).resolve()
    found = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if "dropouts" in child.name and not include_dropouts:
            continue
        meta = child / "bag" / "metadata.yaml"
        if not meta.exists():
            meta = child / "metadata.yaml"
        if not meta.exists():
            continue
        text = meta.read_text(encoding="utf-8", errors="ignore")
        if "/odin1/image/compressed" in text and "/odin1/cloud_slam" in text:
            found.append(child)
    return found


def batch_main():
    parser = argparse.ArgumentParser(description="批量构建目录下所有 Odin1 场景的立即可查询场景图")
    parser.add_argument("bags", nargs="*", help="指定若干场景目录；留空则扫描 --root")
    parser.add_argument("--root", default="~/bags", help="批量扫描根目录 (默认: ~/bags)")
    parser.add_argument("--report-dir", default=None, help="汇总报告输出目录 (默认: <root>/scene_graph_batch)")
    parser.add_argument("--calibration", default=None, help="标定文件路径覆盖")
    parser.add_argument("--config", default=None, help="自定义配置 YAML")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="覆盖配置项")
    parser.add_argument("--stride", type=int, default=None, help="统一抽帧步长覆盖")
    parser.add_argument("--include-dropouts", action="store_true", help="包含 *_dropouts 错误案例包")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    if args.stride is not None:
        cfg["input"]["stride"] = args.stride

    targets = [Path(expand(b)).resolve() for b in args.bags] if args.bags else discover_bags(args.root, args.include_dropouts)
    if not targets:
        raise SystemExit("未发现任何包含 Odin1 图像与点云话题的 rosbag 目录。")

    report_dir = Path(expand(args.report_dir)).resolve() if args.report_dir else (Path(expand(args.root)).resolve() / "scene_graph_batch")
    report_dir.mkdir(parents=True, exist_ok=True)

    print(f"[batch] 共发现 {len(targets)} 个待处理场景: {[t.name for t in targets]}", flush=True)
    rclpy.init()
    summaries = []
    try:
        detector = DetectorSet(cfg["detectors"], cfg["classes"], cfg["detection"])
        for target in targets:
            graph, out_path = run_single_bag(target, cfg, detector=detector, cli_calib=args.calibration)
            summaries.append({
                "scene": graph["source"]["bag_name"],
                "output_dir": str(out_path),
                "frames": graph["source"]["input_stats"]["frames"],
                "elapsed_s": graph["pipeline"]["elapsed_s"],
                "object_count": graph["summary"]["object_count"],
                "class_counts": graph["summary"]["class_counts"],
                "edge_count": graph["summary"]["edge_count"],
                "relation_counts": graph["summary"]["relation_counts"],
                "nearest_chair_to_table": graph["summary"]["nearest_chair_to_table"],
            })
            gc.collect()
    finally:
        rclpy.shutdown()

    atomic_json_write(report_dir / "batch_summary.json", {"scenes": summaries})
    lines = [
        "# 多场景自动建图批处理汇总报告",
        "",
        "| 场景 | 对齐帧数 | 耗时 (s) | 物体总数 | 类别分布 | 关系总数 | 关系分布 | “桌子旁边的椅子”自动答案 |",
        "| --- | ---: | ---: | ---: | --- | ---: | --- | --- |",
    ]
    for s in summaries:
        cls_str = ", ".join(f"{k}:{v}" for k, v in s["class_counts"].items()) or "-"
        rel_str = ", ".join(f"{k}:{v}" for k, v in s["relation_counts"].items()) or "-"
        nct = s["nearest_chair_to_table"]
        ans = f"`{nct['target_name']} ({nct['target_id']})` @ `{nct['surface_distance_m']:.3f}m`" if nct else "-"
        lines.append(
            f"| `{s['scene']}` | {s['frames']} | {s['elapsed_s']:.1f} | **{s['object_count']}** | "
            f"{cls_str} | **{s['edge_count']}** | {rel_str} | {ans} |"
        )
    (report_dir / "batch_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[batch] 汇总报告已保存至: {report_dir / 'batch_summary.md'}", flush=True)


def load_ply_xyz(ply_path):
    if not ply_path.exists():
        return np.empty((0, 3), dtype=np.float32)
    lines = ply_path.read_text(encoding="utf-8").splitlines()
    try:
        start = lines.index("end_header") + 1
    except ValueError:
        return np.empty((0, 3), dtype=np.float32)
    pts = []
    for line in lines[start:]:
        parts = line.split()
        if len(parts) >= 3:
            pts.append([float(parts[0]), float(parts[1]), float(parts[2])])
    return np.array(pts, dtype=np.float32) if pts else np.empty((0, 3), dtype=np.float32)


def query_main():
    parser = argparse.ArgumentParser(description="对已生成的 scene_graph.json 执行空间关系与语义导航目标查询")
    parser.add_argument("graph", help="scene_graph.json 路径或其所在目录")
    parser.add_argument("--target", default="chair", help="目标物体类别 (默认: chair)")
    parser.add_argument("--near-class", default=None, help="按靠近某参照类别排序 (如: table)")
    parser.add_argument("--color", default=None, help="颜色过滤 (如: white, black, gray, green)")
    parser.add_argument("--nav-side", choices=["left", "right", "front", "behind"], default=None,
                        help="计算相对目标某侧的导航目标点")
    parser.add_argument("--distance", type=float, default=1.0, help="导航目标偏移距离 (m，默认 1.0)")
    parser.add_argument("--observer", default=None, help="观察者坐标 x,y,z (默认采用图中记录的起始位置)")
    args = parser.parse_args()

    gp = Path(expand(args.graph)).resolve()
    if gp.is_dir():
        gp = gp / "scene_graph.json"
    graph = json.loads(gp.read_text(encoding="utf-8"))
    base_dir = gp.parent
    objects = graph["objects"]
    point_map = {}
    for obj in objects:
        uri = obj["geometry"].get("pointcloud_uri")
        if uri:
            point_map[obj["id"]] = load_ply_xyz(base_dir / uri)

    if args.observer:
        obs_pos = [float(x) for x in args.observer.split(",")]
        if len(obs_pos) == 2:
            obs_pos.append(0.0)
    else:
        obs_pos = graph["conventions"].get("direction_reference", {}).get("observer_position_odom", [0.0, 0.0, 0.0])
    obs_yaw = graph["conventions"].get("direction_reference", {}).get("observer_forward_yaw_rad", 0.0)

    if args.near_class and not args.nav_side:
        ranked = rank_neighbors_to_class(objects, point_map, target_label=args.target, anchor_label=args.near_class)
        if args.color:
            ranked = [r for r in ranked if r["target_color"] == args.color]
        print(json.dumps({"query": f"{args.target} near {args.near_class}", "results": ranked}, ensure_ascii=False, indent=2))
        return

    if args.nav_side:
        res = compute_semantic_nav_goal(
            objects,
            point_map=point_map,
            target_label=args.target,
            color=args.color,
            near_label=args.near_class,
            side=args.nav_side,
            distance_m=args.distance,
            observer_pos=obs_pos,
            observer_yaw=obs_yaw,
        )
        print(json.dumps({"query": "semantic_nav_goal", "result": res}, ensure_ascii=False, indent=2))
        return

    filtered = [
        o for o in objects
        if (not args.target or o["semantic"]["label"] == args.target)
        and (not args.color or o.get("attributes", {}).get("color") == args.color)
    ]
    print(json.dumps({"matched_count": len(filtered), "objects": filtered}, ensure_ascii=False, indent=2))

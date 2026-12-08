"""三维实例提取、跨帧匈牙利关联、多视角体素融合与后处理合并。"""
from collections import Counter
import math

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .geometry import (
    ProjectedCloud,
    VoxelSet,
    aabb,
    erode_mask,
    gravity_obb,
    largest_cluster,
    overlap_ratio,
    voxel_downsample,
)


def extract_color(image_bgr, mask):
    """从腐蚀后实例掩码中统计主色名称与中位 RGB。"""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return "unknown", [128, 128, 128]
    step = max(1, len(ys) // 4000)
    bgr = image_bgr[ys[::step], xs[::step]]
    med_bgr = np.median(bgr, axis=0)
    rgb = [int(round(med_bgr[2])), int(round(med_bgr[1])), int(round(med_bgr[0]))]
    hsv = cv2.cvtColor(bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]

    labels = np.full(len(h), "gray", dtype=object)
    dark = v < 52
    low_sat = (~dark) & (s < 42)
    bright_low_sat = low_sat & (v >= 165)
    labels[dark] = "black"
    labels[bright_low_sat] = "white"

    chrom = (~dark) & (~low_sat)
    labels[chrom & ((h < 10) | (h >= 165))] = "red"
    labels[chrom & (h >= 10) & (h < 22) & (v < 135)] = "brown"
    labels[chrom & (h >= 10) & (h < 22) & (v >= 135)] = "orange"
    labels[chrom & (h >= 22) & (h < 36)] = "yellow"
    labels[chrom & (h >= 36) & (h < 86)] = "green"
    labels[chrom & (h >= 86) & (h < 134)] = "blue"
    labels[chrom & (h >= 134) & (h < 165)] = "purple"

    counts = Counter(labels.tolist())
    # 室内阴影下的白色物体常呈现部分亮白 + 部分浅灰
    white_n = counts.get("white", 0)
    gray_n = counts.get("gray", 0)
    total = len(h)
    if (white_n + gray_n) > 0.65 * total and (white_n >= 0.28 * total or (np.median(s) < 35 and np.median(v) >= 158)):
        dominant = "white"
    else:
        dominant = counts.most_common(1)[0][0]
    return dominant, rgb


def extract_crop(image_bgr, bbox_xyxy, mask, max_size=320):
    """裁剪带实例轮廓高亮的缩略图（仅保存在最佳观测中，占用极小内存）。"""
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    pad_x, pad_y = int(0.12 * bw), int(0.12 * bh)
    ix1, iy1 = max(0, int(x1) - pad_x), max(0, int(y1) - pad_y)
    ix2, iy2 = min(w, int(x2) + pad_x), min(h, int(y2) + pad_y)
    if ix2 <= ix1 or iy2 <= iy1:
        return None
    crop = image_bgr[iy1:iy2, ix1:ix2].copy()
    sub_mask = mask[iy1:iy2, ix1:ix2].astype(np.uint8) * 255
    contours, _ = cv2.findContours(sub_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(crop, contours, -1, (0, 230, 255), 2)
    ch, cw = crop.shape[:2]
    if max(ch, cw) > max_size:
        scale = max_size / float(max(ch, cw))
        crop = cv2.resize(crop, (max(1, int(cw * scale)), max(1, int(ch * scale))), interpolation=cv2.INTER_AREA)
    return crop


def aabb_overlaps(box_a, box_b, margin=0.4):
    for k in range(3):
        if box_a["max"][k] + margin < box_b["min"][k] or box_b["max"][k] + margin < box_a["min"][k]:
            return False
    return True


class ObjectTrack:
    def __init__(self, node_id, obs, voxel_size, frame_step):
        self.id = node_id
        self.label = obs["detection"]["label"]
        self.label_votes = Counter({self.label: 1})
        self.sources = Counter({obs["detection"]["source"]: 1})
        self.voxels = VoxelSet(voxel_size)
        self.voxels.add(obs["_points"])
        self.position = np.array(obs["geometry"]["position"], dtype=np.float64)
        self.aabb = obs["geometry"]["aabb"]
        self.obb = obs["geometry"]["obb"]
        self.position_history = [obs["geometry"]["position"]]
        self.confidences = [obs["detection"]["confidence"]]
        self.observation_ids = [obs["observation_id"]]
        self.observation_count = 1
        self.first_seen_ns = obs["timestamp_ns"]
        self.last_seen_ns = obs["timestamp_ns"]
        self.last_step = frame_step
        self.color_votes = Counter({obs["attributes"]["color"]: 1})
        self.rgb_history = [obs["attributes"]["rgb"]]
        self.best_crop = obs.get("_crop")
        self.best_crop_score = obs.get("_crop_score", 0.0)
        self.best_frame_index = obs["frame_index"]
        self.merged_from = []
        self._tree = None
        self._pts_cache = None

    def invalidate_cache(self):
        self._tree = None
        self._pts_cache = None

    def points(self, min_hits=1):
        if min_hits == 1 and self._pts_cache is not None:
            return self._pts_cache
        pts = self.voxels.points(min_hits=min_hits)
        if min_hits == 1:
            self._pts_cache = pts
        return pts

    def kdtree(self):
        if self._tree is None:
            pts = self.points(min_hits=1)
            if len(pts) > 0:
                self._tree = cKDTree(pts)
        return self._tree

    def add_observation(self, obs, max_points, frame_step):
        self.label_votes[obs["detection"]["label"]] += 1
        self.sources[obs["detection"]["source"]] += 1
        self.voxels.add(obs["_points"])
        self.voxels.prune(max_points)
        self.invalidate_cache()

        self.position_history.append(obs["geometry"]["position"])
        pts = self.points(min_hits=1)
        if len(pts) >= 3:
            self.position = np.median(pts, axis=0)
            self.aabb = aabb(pts)
            self.obb = gravity_obb(pts)
        else:
            self.position = np.median(np.array(self.position_history[-15:]), axis=0)

        self.confidences.append(obs["detection"]["confidence"])
        self.observation_ids.append(obs["observation_id"])
        self.observation_count += 1
        self.last_seen_ns = max(self.last_seen_ns, obs["timestamp_ns"])
        self.last_step = frame_step
        self.color_votes[obs["attributes"]["color"]] += 1
        self.rgb_history.append(obs["attributes"]["rgb"])
        if obs.get("_crop_score", 0.0) > self.best_crop_score and obs.get("_crop") is not None:
            self.best_crop = obs["_crop"]
            self.best_crop_score = obs["_crop_score"]
            self.best_frame_index = obs["frame_index"]

    def absorb(self, other, max_points):
        """后处理将重复轨迹合并入当前轨迹。"""
        self.label_votes.update(other.label_votes)
        self.sources.update(other.sources)
        # 按置信度加权投票主类别
        self.label = self.label_votes.most_common(1)[0][0]
        self.voxels.merge(other.voxels)
        self.voxels.prune(max_points)
        self.invalidate_cache()
        self.position_history.extend(other.position_history)
        self.confidences.extend(other.confidences)
        self.observation_ids.extend(other.observation_ids)
        self.observation_count += other.observation_count
        self.first_seen_ns = min(self.first_seen_ns, other.first_seen_ns)
        self.last_seen_ns = max(self.last_seen_ns, other.last_seen_ns)
        self.color_votes.update(other.color_votes)
        self.rgb_history.extend(other.rgb_history)
        if other.best_crop_score > self.best_crop_score and other.best_crop is not None:
            self.best_crop = other.best_crop
            self.best_crop_score = other.best_crop_score
            self.best_frame_index = other.best_frame_index
        self.merged_from.append(other.id)
        self.merged_from.extend(other.merged_from)


class SceneGraphMapper:
    def __init__(self, cfg, calib, detector):
        self.cfg = cfg
        self.calib = calib
        self.detector = detector
        self.tracks = {}
        self.observations = []
        self.next_node_id = 1
        self.frame_step = 0
        self.stats = Counter()
        self.debug_frames = []

    def class_param(self, label, key, fallback=None):
        cls_cfg = self.cfg["classes"]
        if label in cls_cfg and key in cls_cfg[label]:
            return cls_cfg[label][key]
        if key in cls_cfg["default"]:
            return cls_cfg["default"][key]
        return fallback

    def check_extent(self, label, obb, tolerance=1.0):
        sx, sy, sz = obb["size"]
        length, width = max(sx, sy), min(sx, sy)
        max_ext = self.class_param(label, "max_extent")
        min_h = self.class_param(label, "min_height", 0.05)
        min_l = self.class_param(label, "min_length", 0.15)
        if length > tolerance * max_ext[0] or width > tolerance * max_ext[1] or sz > tolerance * max_ext[2]:
            return False, "extent_too_large"
        if sz < min_h / tolerance:
            return False, "height_too_small"
        if length < min_l / tolerance:
            return False, "length_too_small"
        return True, "ok"

    def process_frame(self, frame, debug_dir=None):
        self.frame_step += 1
        detections, det_stats = self.detector(frame.image)
        for k, v in det_stats.items():
            self.stats[f"det_{k}"] += v

        gcfg = self.cfg["geometry"]
        proj = ProjectedCloud(frame.cloud_odom, frame.T_camera_odom, self.calib, frame.image.shape[:2], gcfg)
        if proj.total_in_image == 0:
            self.stats["empty_projected_cloud"] += 1

        # 按掩码面积从小到大处理：较小的前景物体优先保留，从大背景物体（如长桌、白板）中扣除前景重叠像素
        indexed_dets = sorted(
            [(int(d.mask.sum()), idx, d) for idx, d in enumerate(detections)],
            key=lambda item: (item[0], -item[2].confidence),
        )
        fg_ratio = self.cfg["detection"].get("foreground_area_ratio", 0.70)
        claimed_masks = []  # (area, raw_mask)
        frame_obs = []
        h, w = frame.image.shape[:2]

        for area, _, det in indexed_dets:
            clean_mask = erode_mask(det.mask, gcfg["mask_erode_px"])
            for prev_area, prev_mask in claimed_masks:
                if prev_area < fg_ratio * area:
                    clean_mask = clean_mask & (~prev_mask)
            claimed_masks.append((area, det.mask))

            pts_odom, depths, _, _ = proj.select(clean_mask)
            if len(pts_odom) < gcfg["min_points"]:
                self.stats["rej_few_projected_points"] += 1
                continue

            median_depth = float(np.median(depths))
            eps = max(gcfg["dbscan_eps_m"], gcfg.get("dbscan_depth_scale", 0.035) * median_depth)
            cluster_pts = largest_cluster(pts_odom, eps=eps, min_points=gcfg["dbscan_min_points"])
            if len(cluster_pts) < gcfg["min_points"]:
                self.stats["rej_dbscan_sparse"] += 1
                continue

            obs_pts = voxel_downsample(cluster_pts, gcfg["voxel_m"])
            if len(obs_pts) < max(5, gcfg["min_points"] // 2):
                self.stats["rej_too_few_voxels"] += 1
                continue

            obb = gravity_obb(obs_pts)
            ok, reason = self.check_extent(det.label, obb)
            if not ok:
                self.stats[f"rej_{reason}"] += 1
                continue

            box_aabb = aabb(obs_pts)
            pos = np.median(obs_pts, axis=0)
            color_name, rgb = extract_color(frame.image, clean_mask)

            x1, y1, x2, y2 = det.bbox_xyxy
            near_border = (x1 < 12) or (y1 < 12) or (x2 > w - 12) or (y2 > h - 12)
            crop_score = det.confidence * math.log1p(len(cluster_pts)) * (0.65 if near_border else 1.0)
            crop = extract_crop(frame.image, det.bbox_xyxy, det.mask, self.cfg["output"]["crop_max_size"])

            obs = {
                "observation_id": f"obs_{len(self.observations) + len(frame_obs):06d}",
                "frame_index": frame.index,
                "timestamp_ns": frame.stamp_ns,
                "object_id": None,
                "detection": {
                    "label": det.label,
                    "raw_label": det.raw_label,
                    "confidence": round(det.confidence, 4),
                    "bbox_xyxy": det.bbox_xyxy,
                    "source": det.source,
                },
                "attributes": {
                    "color": color_name,
                    "rgb": rgb,
                },
                "geometry": {
                    "frame": self.cfg["input"]["global_frame"],
                    "position": [round(float(v), 4) for v in pos.tolist()],
                    "aabb": {
                        "min": [round(float(v), 4) for v in box_aabb["min"]],
                        "max": [round(float(v), 4) for v in box_aabb["max"]],
                    },
                    "obb": {
                        "center": [round(float(v), 4) for v in obb["center"]],
                        "size": [round(float(v), 4) for v in obb["size"]],
                        "yaw": round(float(obb["yaw"]), 4),
                    },
                    "raw_point_count": int(len(cluster_pts)),
                    "voxel_count": int(len(obs_pts)),
                    "depth_median_m": round(median_depth, 4),
                },
                "association": {},
                "_points": obs_pts,
                "_crop": crop,
                "_crop_score": crop_score,
            }
            frame_obs.append(obs)
            self.stats["valid_observations"] += 1

        self.associate(frame_obs)
        self.cleanup_stale_tracks()

        if debug_dir is not None:
            self._save_debug_frame(debug_dir, frame, proj, detections, frame_obs)

        for obs in frame_obs:
            obs.pop("_points", None)
            obs.pop("_crop", None)
            obs.pop("_crop_score", None)
            self.observations.append(obs)

        print(
            f"[mapper] frame {frame.index:4d}: {len(detections):2d} dets -> "
            f"{len(frame_obs):2d} valid 3D obs | {len(self.tracks):2d} active tracks",
            flush=True,
        )

    def associate(self, frame_obs):
        if not frame_obs:
            return
        acfg = self.cfg["association"]
        w_geom = acfg["geometric_weight"]
        radius = acfg["overlap_radius_m"]
        min_sim = acfg["min_similarity"]
        max_pts = self.cfg["mapping"]["max_track_points"]

        track_ids = list(self.tracks.keys())
        if not track_ids:
            for obs in frame_obs:
                self._create_track(obs)
            return

        sim_matrix = np.zeros((len(frame_obs), len(track_ids)), dtype=np.float64)
        obs_trees = [cKDTree(obs["_points"]) for obs in frame_obs]

        for i, obs in enumerate(frame_obs):
            pos = np.array(obs["geometry"]["position"], dtype=np.float64)
            label = obs["detection"]["label"]
            gate = self.class_param(label, "gate")
            candidates = []
            for j, tid in enumerate(track_ids):
                track = self.tracks[tid]
                if track.label != label:
                    continue
                dist = float(np.linalg.norm(pos - track.position))
                if dist > max(2.5 * gate, gate + 1.5) and not aabb_overlaps(obs["geometry"]["aabb"], track.aabb, 0.4):
                    continue
                ov_obs = overlap_ratio(obs["_points"], track.kdtree(), radius)
                ov_trk = overlap_ratio(track.points(min_hits=1), obs_trees[i], radius)
                ov = max(ov_obs, ov_trk)
                dist_sim = max(0.0, 1.0 - dist / max(gate, 1e-3))
                sim = w_geom * ov + (1.0 - w_geom) * dist_sim
                sim_matrix[i, j] = sim
                candidates.append({
                    "object_id": tid,
                    "similarity": round(sim, 4),
                    "overlap": round(ov, 4),
                    "center_distance_m": round(dist, 4),
                })
            candidates.sort(key=lambda item: -item["similarity"])
            obs["association"]["candidates"] = candidates[:3]

        cost_matrix = np.where(sim_matrix >= min_sim, 1.0 - sim_matrix, 1e6)
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        matched_obs = set()

        for r, c in zip(row_ind, col_ind):
            sim = sim_matrix[r, c]
            if sim < min_sim:
                continue
            matched_obs.add(r)
            tid = track_ids[c]
            track = self.tracks[tid]
            dist = float(np.linalg.norm(np.array(frame_obs[r]["geometry"]["position"]) - track.position))
            frame_obs[r]["object_id"] = tid
            frame_obs[r]["association"].update({
                "decision": "matched",
                "similarity": round(float(sim), 4),
                "distance_m": round(dist, 4),
            })
            track.add_observation(frame_obs[r], max_pts, self.frame_step)
            self.stats["assoc_matched"] += 1

        for i, obs in enumerate(frame_obs):
            if i not in matched_obs:
                self._create_track(obs)

    def _create_track(self, obs):
        tid = f"obj_{self.next_node_id:06d}"
        self.next_node_id += 1
        obs["object_id"] = tid
        obs["association"]["decision"] = "created"
        self.tracks[tid] = ObjectTrack(tid, obs, self.cfg["geometry"]["voxel_m"], self.frame_step)
        self.stats["assoc_created"] += 1

    def cleanup_stale_tracks(self):
        stale_limit = self.cfg["mapping"].get("stale_tentative_frames", 30)
        to_remove = [
            tid for tid, trk in self.tracks.items()
            if trk.observation_count == 1 and (self.frame_step - trk.last_step) > stale_limit
        ]
        for tid in to_remove:
            del self.tracks[tid]
            self.stats["stale_tentative_pruned"] += 1

    def _save_debug_frame(self, debug_dir, frame, proj, detections, frame_obs):
        vis = frame.image.copy()
        for u, v in zip(proj.u[::6], proj.v[::6]):
            cv2.circle(vis, (int(u), int(v)), 1, (80, 220, 80), -1)
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det.bbox_xyxy]
            color = tuple(int(c) for c in reversed(self.class_param(det.label, "color")))
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            cv2.putText(vis, f"{det.label} {det.confidence:.2f}", (x1, max(18, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        for obs in frame_obs:
            x1, y1, x2, y2 = [int(v) for v in obs["detection"]["bbox_xyxy"]]
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            cv2.putText(vis, str(obs["object_id"]), (max(5, cx - 45), cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imwrite(str(debug_dir / f"frame_{frame.index:06d}.jpg"), vis)

    def finalize(self, include_tentative=False):
        """后处理：重复节点合并、多视角体素滤波、几何与质量指标汇总。"""
        mcfg = self.cfg["mapping"]
        gcfg = self.cfg["geometry"]
        min_obs = mcfg["min_observations"]
        radius = self.cfg["association"]["overlap_radius_m"]

        # 仅对达到观测次数（或至少 2 次可被吸收的片段）执行合并
        candidates = [
            trk for trk in self.tracks.values()
            if trk.observation_count >= (1 if include_tentative else min(2, min_obs))
        ]
        candidates.sort(key=lambda t: (-t.observation_count, t.id))

        merged = True
        while merged and len(candidates) > 1:
            merged = False
            for i in range(len(candidates)):
                a = candidates[i]
                if a.observation_count < min_obs and not include_tentative:
                    continue
                pts_a = a.points(min_hits=1)
                tree_a = a.kdtree()
                if len(pts_a) == 0 or tree_a is None:
                    continue
                for j in range(i + 1, len(candidates)):
                    b = candidates[j]
                    if not aabb_overlaps(a.aabb, b.aabb, margin=0.25):
                        continue
                    pts_b = b.points(min_hits=1)
                    tree_b = b.kdtree()
                    if len(pts_b) == 0 or tree_b is None:
                        continue
                    ov_ba = overlap_ratio(pts_b, tree_a, radius)
                    ov_ab = overlap_ratio(pts_a, tree_b, radius)
                    if a.label == b.label:
                        if max(ov_ba, ov_ab) < mcfg["merge_overlap"]:
                            continue
                        combined_obb = gravity_obb(np.concatenate([pts_a, pts_b]))
                        ok, _ = self.check_extent(a.label, combined_obb, tolerance=1.15)
                        if not ok:
                            continue
                        a.absorb(b, mcfg["max_track_points"])
                    else:
                        score_a = a.observation_count * float(np.mean(a.confidences))
                        score_b = b.observation_count * float(np.mean(b.confidences))
                        if min(ov_ba, ov_ab) >= mcfg["merge_cross_label_overlap"]:
                            a.absorb(b, mcfg["max_track_points"])
                        elif ov_ba >= 0.72 and score_a >= 2.5 * score_b:
                            # 弱类别局部子点云（如椅背局部被误判为 cabinet）落入主导实例内部，抑制该局部误检而不污染主导几何
                            a.merged_from.append(b.id)
                            a.merged_from.extend(b.merged_from)
                        else:
                            continue
                    candidates.pop(j)
                    self.stats["post_merged_nodes"] += 1
                    merged = True
                    break
                if merged:
                    break

        # 估计场景地面高度（用于校验椅子、桌子、门等落地物体，过滤悬空百叶窗或桌面纸箱误检）
        bottom_zs = [
            trk.aabb["min"][2] for trk in candidates
            if trk.observation_count >= min_obs and trk.label in ("chair", "table", "cabinet", "trash_bin")
        ]
        floor_z = float(np.percentile(bottom_zs, 15)) if len(bottom_zs) >= 3 else None

        finalized = []
        for trk in candidates:
            status = "confirmed" if trk.observation_count >= min_obs else "tentative"
            if status != "confirmed" and not include_tentative:
                continue

            all_pts = trk.voxels.points(min_hits=1)
            multi_pts = trk.voxels.points(min_hits=mcfg["min_voxel_hits"])
            multi_hit_ratio = float(len(multi_pts)) / max(1, len(all_pts))

            if trk.observation_count >= max(4, min_obs + 1) and len(multi_pts) >= gcfg["min_points"]:
                clean_pts = multi_pts
                voxel_mode = f"min_hits_{mcfg['min_voxel_hits']}"
            else:
                clean_pts = all_pts
                voxel_mode = "min_hits_1"

            clustered = largest_cluster(
                clean_pts,
                eps=max(gcfg["dbscan_eps_m"], 0.18),
                min_points=min(gcfg["dbscan_min_points"], max(3, len(clean_pts) // 3)),
            )
            if len(clustered) >= max(5, gcfg["min_points"] // 2):
                clean_pts = clustered

            if len(clean_pts) < gcfg["min_points"]:
                self.stats["rej_final_sparse"] += 1
                continue

            pos = np.median(clean_pts, axis=0)
            box_aabb = aabb(clean_pts)
            obb = gravity_obb(clean_pts)

            # 最终几何范围复核（宽松 15% 容差，防止多帧滤波后碎片或越界节点漏入）
            ok, _ = self.check_extent(trk.label, obb, tolerance=1.18)
            if not ok:
                self.stats["rej_final_extent"] += 1
                continue

            if floor_z is not None and self.class_param(trk.label, "floor_grounded", False):
                if box_aabb["min"][2] > floor_z + 0.55:
                    self.stats["rej_not_floor_grounded"] += 1
                    continue

            pos_hist = np.array(trk.position_history, dtype=np.float64)
            if len(pos_hist) >= 2:
                pos_std = float(np.linalg.norm(np.std(pos_hist, axis=0)))
            else:
                pos_std = 0.0

            # 颜色汇总
            total_c = sum(trk.color_votes.values())
            w_n = trk.color_votes.get("white", 0)
            g_n = trk.color_votes.get("gray", 0)
            if (w_n + g_n) > 0.65 * total_c and w_n >= 0.25 * total_c:
                final_color = "white"
            else:
                final_color = trk.color_votes.most_common(1)[0][0]
            med_rgb = np.median(np.array(trk.rgb_history), axis=0).round().astype(int).tolist()

            finalized.append((trk, clean_pts, {
                "id": trk.id,
                "name": "",  # 稍后按类别和观测数分配 chair_01, table_01 等可读别名
                "semantic": {
                    "label": trk.label,
                    "mean_confidence": round(float(np.mean(trk.confidences)), 4),
                    "max_confidence": round(float(np.max(trk.confidences)), 4),
                    "sources": dict(trk.sources),
                    "label_votes": dict(trk.label_votes),
                },
                "attributes": {
                    "color": final_color,
                    "rgb": med_rgb,
                    "color_votes": dict(trk.color_votes),
                },
                "geometry": {
                    "frame": self.cfg["input"]["global_frame"],
                    "position": [round(float(v), 4) for v in pos.tolist()],
                    "position_type": "fused_voxel_median",
                    "aabb": {
                        "min": [round(float(v), 4) for v in box_aabb["min"]],
                        "max": [round(float(v), 4) for v in box_aabb["max"]],
                    },
                    "obb": {
                        "center": [round(float(v), 4) for v in obb["center"]],
                        "size": [round(float(v), 4) for v in obb["size"]],
                        "yaw": round(float(obb["yaw"]), 4),
                    },
                    "quality": {
                        "voxel_count": int(len(clean_pts)),
                        "raw_voxel_count": int(len(all_pts)),
                        "multi_hit_ratio": round(multi_hit_ratio, 4),
                        "voxel_filter_mode": voxel_mode,
                        "observation_position_std_m": round(pos_std, 4),
                    },
                },
                "tracking": {
                    "status": status,
                    "observation_count": trk.observation_count,
                    "first_seen_ns": trk.first_seen_ns,
                    "last_seen_ns": trk.last_seen_ns,
                    "best_frame_index": trk.best_frame_index,
                    "merged_from": sorted(set(trk.merged_from)),
                },
            }))

        # 按类别 + 观测次数降序分配 chair_01, chair_02, table_01...
        per_class_counter = Counter()
        for _, _, obj in sorted(finalized, key=lambda item: (item[2]["semantic"]["label"], -item[2]["tracking"]["observation_count"], item[2]["id"])):
            label = obj["semantic"]["label"]
            per_class_counter[label] += 1
            obj["name"] = f"{label}_{per_class_counter[label]:02d}"

        # 最终输出列表按 id 排序
        finalized.sort(key=lambda item: item[2]["id"])
        objects = [item[2] for item in finalized]
        point_map = {item[2]["id"]: item[1] for item in finalized}
        crop_map = {item[2]["id"]: item[0].best_crop for item in finalized if item[0].best_crop is not None}
        return objects, point_map, crop_map

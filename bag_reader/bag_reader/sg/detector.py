"""检测与实例分割：闭集 YOLO 与 YOLOE 文本提示模型的统一封装。"""
import gc
import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Detection:
    label: str            # 场景图类别
    raw_label: str        # 模型原始类别或文本提示
    confidence: float
    mask: np.ndarray      # 原图尺寸布尔掩码
    bbox_xyxy: list
    source: str
    extra: dict = field(default_factory=dict)


def expand(path):
    return str(Path(os.path.expanduser(path)))


def build_prompt_model(weights, prompts, cache_dir):
    """YOLOE 文本提示：首次运行计算文本嵌入并缓存为独立权重，之后直接加载，无需文本编码器。"""
    from ultralytics import YOLOE
    key = hashlib.md5(("|".join(prompts) + Path(weights).name).encode("utf-8")).hexdigest()[:10]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_dir / f"{Path(weights).stem}_{key}.pt"
    if cached.exists():
        model = YOLOE(str(cached))
        if list(model.names.values()) == list(prompts):
            return model, cached
    cwd = os.getcwd()
    os.chdir(cache_dir)  # 文本编码器 mobileclip 下载/读取到缓存目录
    try:
        model = YOLOE(weights)
        model.set_classes(list(prompts), model.get_text_pe(list(prompts)))
        model.save(str(cached))
        del model
        gc.collect()
    finally:
        os.chdir(cwd)
    return YOLOE(str(cached)), cached


class DetectorSet:
    def __init__(self, cfg, class_cfg, det_cfg):
        from ultralytics import YOLO
        self.class_cfg = class_cfg
        self.det_cfg = det_cfg
        self.models = []
        for spec in cfg:
            weights = expand(spec["weights"])
            labels = spec["labels"]
            if spec.get("kind") == "text_prompt":
                distractors = [d for d in spec.get("distractors", []) if d not in labels]
                prompts = list(labels.keys()) + distractors
                cache_dir = Path(weights).parent / "prompt_cache"
                model, cached = build_prompt_model(weights, prompts, cache_dir)
                print(
                    f"[detector] {spec['name']}: prompts {list(labels.keys())} "
                    f"+ distractors {distractors} (cache {cached.name})",
                    flush=True,
                )
            else:
                model = YOLO(weights)
                print(f"[detector] {spec['name']}: closed-set, keep {list(labels.keys())}", flush=True)
            self.models.append((spec, model))

    def class_param(self, label, key):
        return self.class_cfg.get(label, {}).get(key, self.class_cfg["default"][key])

    def __call__(self, image):
        detections = []
        veto_masks = []
        stats = {"raw": 0, "low_conf": 0, "small_mask": 0, "duplicate": 0, "distractor": 0, "vetoed": 0}
        height, width = image.shape[:2]
        for spec, model in self.models:
            result = model.predict(image, imgsz=spec.get("image_size", 1280),
                                   conf=spec.get("confidence", 0.25),
                                   retina_masks=spec.get("retina_masks", False),
                                   verbose=False)[0]
            if result.masks is None:
                continue
            masks = result.masks.data.cpu().numpy()
            veto_set = set(spec.get("veto_labels", []))
            distractor_set = set(spec.get("distractors", []))
            for i, box in enumerate(result.boxes):
                raw = result.names[int(box.cls)]
                confidence = float(box.conf)
                if raw in veto_set and confidence >= 0.30:
                    vm = masks[i]
                    if vm.shape != (height, width):
                        vm = cv2.resize(vm, (width, height), interpolation=cv2.INTER_LINEAR)
                    veto_masks.append((vm > 0.5)[::4, ::4])
                    continue
                if raw in distractor_set:
                    stats["distractor"] += 1
                    continue
                if raw not in spec["labels"]:
                    continue
                stats["raw"] += 1
                label = spec["labels"][raw]
                if confidence < self.class_param(label, "conf"):
                    stats["low_conf"] += 1
                    continue
                mask = masks[i]
                if mask.shape != (height, width):
                    mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR)
                mask = mask > 0.5
                if mask.sum() < self.det_cfg["min_mask_pixels"]:
                    stats["small_mask"] += 1
                    continue
                detections.append(Detection(label, raw, confidence, mask,
                                            [round(float(v), 1) for v in box.xyxy[0].tolist()],
                                            spec["name"]))
        if veto_masks:
            filtered = []
            for det in detections:
                small = det.mask[::4, ::4]
                area = small.sum()
                if any(
                    np.logical_and(small, vm).sum() / max(area + vm.sum() - np.logical_and(small, vm).sum(), 1) >= 0.45
                    for vm in veto_masks
                ):
                    stats["vetoed"] += 1
                    continue
                filtered.append(det)
            detections = filtered
        kept = self.suppress(detections)
        stats["duplicate"] = len(detections) - len(kept)
        return kept, stats

    def suppress(self, detections):
        """按置信度排序，同类掩码 IoU 高或异类几乎重合时去重。"""
        detections = sorted(detections, key=lambda d: -d.confidence)
        kept = []
        smalls = []
        areas = []
        for det in detections:
            small = det.mask[::4, ::4]
            area = small.sum()
            duplicate = False
            for other, other_small, other_area in zip(kept, smalls, areas):
                inter = np.logical_and(small, other_small).sum()
                iou = inter / max(area + other_area - inter, 1)
                threshold = (self.det_cfg["duplicate_mask_iou"] if det.label == other.label
                             else self.det_cfg["cross_label_mask_iou"])
                if iou >= threshold:
                    duplicate = True
                    other.extra.setdefault("suppressed", []).append(
                        {"label": det.label, "raw": det.raw_label, "conf": round(det.confidence, 3),
                         "source": det.source})
                    break
            if not duplicate:
                kept.append(det)
                smalls.append(small)
                areas.append(area)
        return kept

"""
工业表面缺陷检测（纯 numpy 的经典视觉流水线）
==============================================

不依赖 OpenCV，也不依赖训练数据：自己合成带光照不均与噪声的工件表面灰度图，
再用一条可解释的流水线把缺陷找出来，最后按 IoU / Precision / Recall / F1 评估。

流水线
------
    大尺度背景估计（高斯）-> 差分 -> 阈值分割
    -> 开运算去孤立噪点 -> 连通域标记 -> 面积过滤 -> 缺陷框

关键点是背景尺度要远大于缺陷尺度：缺陷半径约 7~11 px，背景核 sigma=45，
这样缺陷在背景估计里被平均掉，差分图里留下的才是缺陷本身。

同时提供一个「全局阈值」基线做对照：它直接拿整幅图的均值当背景，
在光照梯度下会把亮侧整片判成缺陷，用来说明为什么需要局部背景估计。

适用边界
--------
只处理灰度图上的暗斑 / 亮斑 / 划痕三类合成缺陷，不覆盖纹理背景、
多光照、反光金属面，也没有深度学习模型。结论用于方法对比，不是产线验收指标。

依赖：仅 numpy（画图与实验脚本另需 matplotlib）。
"""

from __future__ import annotations

import math
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "synth_surface", "gaussian_blur", "erode", "dilate", "opening",
    "connected_components", "detect", "detect_global_threshold",
    "bbox_iou", "mask_iou", "mask_dice", "match_detections", "evaluate",
    "DEFAULT_DEFECTS",
]

BBox = Tuple[int, int, int, int]        # (x0, y0, x1, y1)，右/下开区间
BG_SIGMA = 45.0                         # 背景估计尺度，须远大于缺陷尺寸


# ---------------------------------------------------------------------------
# 合成数据
# ---------------------------------------------------------------------------

# 三类缺陷：暗斑、亮斑、细划痕。坐标基于 320x240 的图幅。
DEFAULT_DEFECTS: List[Dict] = [
    {"kind": "dark",   "center": (72, 62),  "radius": 11, "amp": -0.22},
    {"kind": "bright", "center": (225, 78), "radius": 9,  "amp": 0.20},
    {"kind": "scratch", "start": (120, 165), "end": (205, 185),
     "width": 2.2, "amp": -0.18},
    {"kind": "dark",   "center": (268, 190), "radius": 7,  "amp": -0.16},
]


def _scratch_field(h: int, w: int, start: Sequence[float], end: Sequence[float],
                   width: float) -> np.ndarray:
    """点到线段的距离场，用高斯衰减得到细长划痕。"""
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    x0, y0 = float(start[0]), float(start[1])
    x1, y1 = float(end[0]), float(end[1])
    vx, vy = x1 - x0, y1 - y0
    denom = vx * vx + vy * vy
    t = np.clip(((xx - x0) * vx + (yy - y0) * vy) / denom, 0.0, 1.0)
    px, py = x0 + t * vx, y0 + t * vy
    d2 = (xx - px) ** 2 + (yy - py) ** 2
    return np.exp(-d2 / (2.0 * width ** 2))


def synth_surface(
    shape: Tuple[int, int] = (240, 320),
    defects: Optional[Sequence[Dict]] = None,
    noise_sigma: float = 0.02,
    seed: int = 0,
    gradient: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
    """
    返回 (image, gt_mask, defects)。

    - 背景是带明显光照梯度的亮面：x 方向 0.14、y 方向 0.07，叠加低频余弦
      （gradient 可整体缩放，用来做「弱光照 / 强光照」对照）
    - 缺陷按 amp 叠加，|贡献| > 0.04 的区域记入 GT
    - 最后加高斯噪声并裁剪到 [0, 1]
    """
    h, w = shape
    specs = list(DEFAULT_DEFECTS if defects is None else defects)
    yy, xx = np.mgrid[0:h, 0:w].astype(float)

    bg = (0.52
          + gradient * 0.14 * (xx / max(w - 1, 1))
          + gradient * 0.07 * (yy / max(h - 1, 1))
          + gradient * 0.012 * np.cos(2 * np.pi * xx / w))
    contribution = np.zeros((h, w), dtype=float)

    for d in specs:
        kind = d["kind"]
        if kind not in ("dark", "bright", "scratch"):
            raise ValueError("未知缺陷类型: %s" % kind)
        amp = float(d["amp"])
        if kind in ("dark", "bright"):
            cx, cy = float(d["center"][0]), float(d["center"][1])
            r = float(d["radius"])
            field = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * r ** 2))
        else:                                   # scratch
            field = _scratch_field(h, w, d["start"], d["end"], float(d["width"]))
        contribution += amp * field

    gt_mask = np.abs(contribution) > 0.04
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, noise_sigma, size=(h, w)) if noise_sigma > 0 else 0.0
    image = np.clip(bg + contribution + noise, 0.0, 1.0)
    return image, gt_mask, specs


# ---------------------------------------------------------------------------
# 图像基础操作（全部手写，不调 OpenCV）
# ---------------------------------------------------------------------------

def _gauss_kernel(sigma: float) -> np.ndarray:
    radius = max(1, int(math.ceil(3.0 * sigma)))
    t = np.arange(-radius, radius + 1, dtype=float)
    k = np.exp(-t ** 2 / (2.0 * sigma ** 2))
    return k / k.sum()


def _conv1d(img: np.ndarray, k: np.ndarray, axis: int) -> np.ndarray:
    """
    沿 axis 做一维卷积。边界处只对有效像素累加并重新归一化核权重，
    这样对线性光照梯度不会产生边缘伪影（单纯 edge padding 会）。
    """
    pad = len(k) // 2
    h, w = img.shape
    out = np.zeros_like(img, dtype=float)
    wsum = np.zeros_like(img, dtype=float)
    if axis == 1:
        x = np.pad(img, ((0, 0), (pad, pad)), mode="edge")
        valid = np.pad(np.ones((h, w)), ((0, 0), (pad, pad)), mode="constant")
        x = x * valid                      # padding 区不参与累加
        for i, wgt in enumerate(k):
            out += wgt * x[:, i:i + w]
            wsum += wgt * valid[:, i:i + w]
    else:
        x = np.pad(img, ((pad, pad), (0, 0)), mode="edge")
        valid = np.pad(np.ones((h, w)), ((pad, pad), (0, 0)), mode="constant")
        x = x * valid
        for i, wgt in enumerate(k):
            out += wgt * x[i:i + h, :]
            wsum += wgt * valid[i:i + h, :]
    return out / np.maximum(wsum, 1e-12)


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """可分离高斯模糊。sigma 很小时退化为原图。"""
    if sigma <= 0:
        return np.asarray(img, dtype=float).copy()
    k = _gauss_kernel(sigma)
    return _conv1d(_conv1d(np.asarray(img, dtype=float), k, 1), k, 0)


def erode(mask: np.ndarray, k: int = 3) -> np.ndarray:
    """二值腐蚀，k×k 全 1 结构元。"""
    m = np.asarray(mask, dtype=bool)
    if k <= 1:
        return m.copy()
    p = k // 2
    x = np.pad(m, p, mode="constant", constant_values=False)
    h, w = m.shape
    out = np.ones((h, w), dtype=bool)
    for dy in range(k):
        for dx in range(k):
            out &= x[dy:dy + h, dx:dx + w]
    return out


def dilate(mask: np.ndarray, k: int = 3) -> np.ndarray:
    """二值膨胀，k×k 全 1 结构元。"""
    m = np.asarray(mask, dtype=bool)
    if k <= 1:
        return m.copy()
    p = k // 2
    x = np.pad(m, p, mode="constant", constant_values=False)
    h, w = m.shape
    out = np.zeros((h, w), dtype=bool)
    for dy in range(k):
        for dx in range(k):
            out |= x[dy:dy + h, dx:dx + w]
    return out


def opening(mask: np.ndarray, k: int = 3) -> np.ndarray:
    """开运算：先腐蚀再膨胀，去掉孤立噪点而基本保留缺陷形状。"""
    return dilate(erode(mask, k), k)


def connected_components(mask: np.ndarray, connectivity: int = 8,
                         min_area: int = 1) -> Tuple[np.ndarray, List[Dict]]:
    """
    连通域标记（BFS）。返回 (labels, components)，labels 中 0 表示背景。
    每个 component 含 label / area / bbox / centroid。
    """
    m = np.asarray(mask, dtype=bool)
    h, w = m.shape
    labels = np.zeros((h, w), dtype=np.int32)
    comps: List[Dict] = []
    neigh = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        neigh += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    elif connectivity != 4:
        raise ValueError("connectivity 只能是 4 或 8")

    cur = 0
    for y in range(h):
        for x in range(w):
            if not m[y, x] or labels[y, x] != 0:
                continue
            cur += 1
            q = deque([(y, x)])
            labels[y, x] = cur
            pixels: List[Tuple[int, int]] = []
            while q:
                cy, cx = q.popleft()
                pixels.append((cy, cx))
                for dy, dx in neigh:
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and m[ny, nx] and labels[ny, nx] == 0:
                        labels[ny, nx] = cur
                        q.append((ny, nx))
            if len(pixels) >= min_area:
                ys = [p[0] for p in pixels]
                xs = [p[1] for p in pixels]
                comps.append({
                    "label": cur,
                    "area": len(pixels),
                    "bbox": (min(xs), min(ys), max(xs) + 1, max(ys) + 1),
                    "centroid": (float(np.mean(xs)), float(np.mean(ys))),
                })
    return labels, comps


# ---------------------------------------------------------------------------
# 检测器
# ---------------------------------------------------------------------------

def detect(image: np.ndarray, sigma_bg: float = BG_SIGMA, thr: float = 0.06,
           open_k: int = 3, min_area: int = 25,
           connectivity: int = 8) -> Dict:
    """
    局部背景抑制法。返回 pred_mask / detections / 中间量，便于可视化和调试。
    """
    img = np.asarray(image, dtype=float)
    bg = gaussian_blur(img, sigma_bg)
    diff = np.abs(img - bg)
    cand = diff > thr
    cleaned = opening(cand, open_k)
    labels, comps = connected_components(cleaned, connectivity, min_area)
    return {
        "background": bg,
        "diff": diff,
        "candidates": cand,
        "pred_mask": cleaned.copy(),
        "labels": labels,
        "detections": comps,
    }


def detect_global_threshold(image: np.ndarray, thr: float = 0.06,
                            open_k: int = 3, min_area: int = 25) -> Dict:
    """基线：拿全图均值当背景，直接阈值。光照梯度下会把亮侧整片判成缺陷。"""
    img = np.asarray(image, dtype=float)
    diff = np.abs(img - float(img.mean()))
    cand = diff > thr
    cleaned = opening(cand, open_k)
    labels, comps = connected_components(cleaned, 8, min_area)
    return {
        "diff": diff,
        "candidates": cand,
        "pred_mask": cleaned.copy(),
        "labels": labels,
        "detections": comps,
    }


# ---------------------------------------------------------------------------
# 评估
# ---------------------------------------------------------------------------

def bbox_iou(a: BBox, b: BBox) -> float:
    x0 = max(a[0], b[0]); y0 = max(a[1], b[1])
    x1 = min(a[2], b[2]); y1 = min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=bool); b = np.asarray(b, dtype=bool)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 1.0


def mask_dice(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=bool); b = np.asarray(b, dtype=bool)
    inter = np.logical_and(a, b).sum()
    total = a.sum() + b.sum()
    return float(2 * inter / total) if total else 1.0


def match_detections(gt: Sequence[Dict], pred: Sequence[Dict],
                     iou_thr: float = 0.3) -> Dict:
    """按 bbox IoU 贪心一对一匹配，返回 TP / FP / FN 与匹配对。"""
    pairs = []
    for i, g in enumerate(gt):
        for j, p in enumerate(pred):
            v = bbox_iou(g["bbox"], p["bbox"])
            if v >= iou_thr:
                pairs.append((v, i, j))
    pairs.sort(reverse=True)
    used_g, used_p, matched = set(), set(), []
    for v, i, j in pairs:
        if i in used_g or j in used_p:
            continue
        used_g.add(i); used_p.add(j)
        matched.append((i, j, v))
    return {
        "tp": len(matched),
        "fp": len(pred) - len(matched),
        "fn": len(gt) - len(matched),
        "matched": matched,
    }


def evaluate(gt_mask: np.ndarray, result: Dict, iou_thr: float = 0.3) -> Dict:
    """综合指标：mask IoU / Dice，以及按缺陷框统计的 precision / recall / F1。"""
    _, gt_comps = connected_components(gt_mask, 8, min_area=1)
    m = match_detections(gt_comps, result["detections"], iou_thr)
    tp, fp, fn = m["tp"], m["fp"], m["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    loc_errors = []
    for gi, pj, _ in m["matched"]:
        gx, gy = gt_comps[gi]["centroid"]
        px, py = result["detections"][pj]["centroid"]
        loc_errors.append(math.hypot(gx - px, gy - py))

    return {
        "n_gt": len(gt_comps),
        "n_pred": len(result["detections"]),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mask_iou": round(mask_iou(gt_mask, result["pred_mask"]), 4),
        "mask_dice": round(mask_dice(gt_mask, result["pred_mask"]), 4),
        "mean_localization_error_px": round(float(np.mean(loc_errors)), 3) if loc_errors else None,
    }

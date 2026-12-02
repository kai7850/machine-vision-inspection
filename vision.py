"""
工业表面缺陷检测（纯 numpy 的经典视觉流水线）
==============================================

不依赖 OpenCV，也不依赖训练数据：自己合成带光照不均与噪声的工件表面灰度图，
再用一条可解释的流水线把缺陷找出来，最后按 IoU / Precision / Recall / F1 评估。

流水线
------
    大尺度背景估计（高斯）-> 差分 -> 阈值分割
    -> [可选] 闭运算桥接断裂 -> 开运算去孤立噪点
    -> 连通域标记（可选扩展邻接半径）-> 面积过滤 -> 缺陷框

关键点是背景尺度要远大于缺陷尺度：缺陷半径约 7~11 px，背景核 sigma=45，
这样缺陷在背景估计里被平均掉，差分图里留下的才是缺陷本身。

有两处可选开关用于 1 px 细长断裂划痕：
- `close_k`：闭运算（先膨胀后腐蚀）把 1~2 px 的缺口接上，宽度不变；
- `link_radius`：连通域标记时把邻接范围从 1 px 扩到 r px，让断开的段
  归为同一个组件。两条路都能修，实验里做了消融对比。
细线场景还必须把 `open_k` 设为 1：3×3 开运算的腐蚀对 1 px 宽的线零幸存，
会先把整条线抹掉，这一步不做后面两种桥接都无从谈起。

同时提供一个「全局阈值」基线做对照：它直接拿整幅图的均值当背景，
在光照梯度下会把亮侧整片判成缺陷，用来说明为什么需要局部背景估计。

适用边界
--------
只处理灰度图上的暗斑 / 亮斑 / 划痕 / 细长断裂划痕四类合成缺陷，不覆盖纹理背景、
多光照、反光金属面，也没有深度学习模型。结论用于方法对比，不是产线验收指标。

依赖：仅 numpy（画图与实验脚本另需 matplotlib）。
"""

from __future__ import annotations

import math
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "synth_surface", "gaussian_blur", "erode", "dilate", "opening", "closing",
    "connected_components", "detect", "detect_global_threshold",
    "bbox_iou", "mask_iou", "mask_dice", "match_detections", "evaluate",
    "DEFAULT_DEFECTS", "BROKEN_SCRATCH_DEFECTS",
]

BBox = Tuple[int, int, int, int]        # (x0, y0, x1, y1)，右/下开区间
BG_SIGMA = 45.0                         # 背景估计尺度，须远大于缺陷尺寸


# ---------------------------------------------------------------------------
# 合成数据
# ---------------------------------------------------------------------------

# 四类缺陷：暗斑、亮斑、细划痕、细长断裂划痕。坐标基于 320x240 的图幅。
DEFAULT_DEFECTS: List[Dict] = [
    {"kind": "dark",   "center": (72, 62),  "radius": 11, "amp": -0.22},
    {"kind": "bright", "center": (225, 78), "radius": 9,  "amp": 0.20},
    {"kind": "scratch", "start": (120, 165), "end": (205, 185),
     "width": 2.2, "amp": -0.18},
    {"kind": "dark",   "center": (268, 190), "radius": 7,  "amp": -0.16},
]

# 单独的验证样例：一条约 1 px 宽、带三处约 1 px 缺口（线段参数 t 的 0.004
# 区间 × 约 248 px 长度）的暗划痕。断口只从成像里挖掉，真值仍是连续的一条。
# 不用它污染 DEFAULT_DEFECTS，这样原来 6 档噪声实验的数值完全不变。
BROKEN_SCRATCH_DEFECTS: List[Dict] = [
    {"kind": "broken_scratch", "start": (36, 64), "end": (284, 100),
     "width": 1.0, "amp": -0.22,
     "gaps": [(0.24, 0.244), (0.52, 0.524), (0.79, 0.794)]},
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


def _broken_line_field(h: int, w: int, start: Sequence[float], end: Sequence[float],
                       width: float, gaps: Sequence[Sequence[float]]) -> Tuple[np.ndarray, np.ndarray]:
    """
    返回 (完整线场, 可见性掩码)。

    - 完整线场：点到线段距离 <= width/2 的 0/1 硬边细线，用于真值；
    - 可见性掩码：按线段参数 t 把 gaps 里的区间挖成 0，用于成像。

    也就是说「断裂」只发生在图上，真值仍是连续的一条缺陷——这样评估
    才能衡量「把断口接回来」的能力，而不是把断口当成背景。
    """
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    x0, y0 = float(start[0]), float(start[1])
    x1, y1 = float(end[0]), float(end[1])
    vx, vy = x1 - x0, y1 - y0
    denom = vx * vx + vy * vy
    t = np.clip(((xx - x0) * vx + (yy - y0) * vy) / denom, 0.0, 1.0)
    px, py = x0 + t * vx, y0 + t * vy
    d2 = (xx - px) ** 2 + (yy - py) ** 2
    line = (d2 <= (width / 2.0) ** 2 + 1e-12)
    visible = np.ones((h, w), dtype=bool)
    for g in gaps:
        g0, g1 = float(g[0]), float(g[1])
        visible &= ~((t >= g0) & (t <= g1))
    return line.astype(float), visible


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
    - `broken_scratch` 额外带 gaps：断口只从成像里挖掉，真值仍是连续的一条，
      用来验证检测器能否把 1 px 细长断裂接回来
    - 最后加高斯噪声并裁剪到 [0, 1]
    """
    h, w = shape
    specs = list(DEFAULT_DEFECTS if defects is None else defects)
    yy, xx = np.mgrid[0:h, 0:w].astype(float)

    bg = (0.52
          + gradient * 0.14 * (xx / max(w - 1, 1))
          + gradient * 0.07 * (yy / max(h - 1, 1))
          + gradient * 0.012 * np.cos(2 * np.pi * xx / w))
    contribution_gt = np.zeros((h, w), dtype=float)
    contribution_img = np.zeros((h, w), dtype=float)

    for d in specs:
        kind = d["kind"]
        if kind not in ("dark", "bright", "scratch", "broken_scratch"):
            raise ValueError("未知缺陷类型: %s" % kind)
        amp = float(d["amp"])
        visible = None
        if kind in ("dark", "bright"):
            cx, cy = float(d["center"][0]), float(d["center"][1])
            r = float(d["radius"])
            field = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * r ** 2))
        elif kind == "scratch":
            field = _scratch_field(h, w, d["start"], d["end"], float(d["width"]))
        else:                                   # broken_scratch
            field, visible = _broken_line_field(
                h, w, d["start"], d["end"], float(d["width"]), d.get("gaps", []))
        contribution_gt += amp * field
        contribution_img += amp * field if visible is None else amp * field * visible

    gt_mask = np.abs(contribution_gt) > 0.04
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, noise_sigma, size=(h, w)) if noise_sigma > 0 else 0.0
    image = np.clip(bg + contribution_img + noise, 0.0, 1.0)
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


def closing(mask: np.ndarray, k: int = 3) -> np.ndarray:
    """闭运算：先膨胀再腐蚀，桥接 1~k-1 px 的断口而不整体加宽缺陷。"""
    return erode(dilate(mask, k), k)


def connected_components(mask: np.ndarray, connectivity: int = 8,
                         min_area: int = 1,
                         link_radius: int = 1) -> Tuple[np.ndarray, List[Dict]]:
    """
    连通域标记（BFS）。返回 (labels, components)，labels 中 0 表示背景。
    每个 component 含 label / area / bbox / centroid。

    - `connectivity`：link_radius=1 时取 4 / 8 邻接；
    - `link_radius` > 1 时把邻接扩成欧氏距离 <= r 的偏移集合。BFS 只从
      前景像素出发、只连前景像素，因此标签不会涂到背景上，只是把相距
      <= r px 的断开段判定为同一个组件。
    """
    m = np.asarray(mask, dtype=bool)
    h, w = m.shape
    labels = np.zeros((h, w), dtype=np.int32)
    comps: List[Dict] = []
    if link_radius < 1:
        raise ValueError("link_radius 必须 >= 1")
    if connectivity not in (4, 8):
        raise ValueError("connectivity 只能是 4 或 8")
    if link_radius == 1:
        neigh = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        if connectivity == 8:
            neigh += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    else:
        r = link_radius
        neigh = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)
                 if 0 < dy * dy + dx * dx <= r * r]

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
            if len(pixels) < min_area:
                # 面积不足的组件不进结果，也要把 labels 里刚打的标签清掉，
                # 否则 labels > 0 仍会包含这些噪点像素。
                for py, px in pixels:
                    labels[py, px] = 0
                continue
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
           connectivity: int = 8, close_k: int = 1,
           link_radius: int = 1) -> Dict:
    """
    局部背景抑制法。返回 pred_mask / detections / 中间量，便于可视化和调试。

    三个新增/暴露的开关，默认全部关闭，默认调用行为与早期版本完全一致：

    - `close_k` > 1：阈值后先做闭运算，桥接细长缺陷上的 1~2 px 断口；
    - `open_k` = 1：跳过开运算。1 px 宽的线经不起 3×3 腐蚀，细线模式必须关掉；
    - `link_radius` > 1：连通域标记时扩展邻接半径，是「改连通规则」的另一种桥接。

    `connectivity` 继续控制 link_radius=1 时的 4 / 8 邻接。
    """
    img = np.asarray(image, dtype=float)
    bg = gaussian_blur(img, sigma_bg)
    diff = np.abs(img - bg)
    cand = diff > thr
    bridged = closing(cand, close_k) if close_k > 1 else cand.copy()
    cleaned = opening(bridged, open_k) if open_k > 1 else bridged.copy()
    labels, comps = connected_components(cleaned, connectivity, min_area, link_radius)
    # pred_mask 只保留通过面积过滤的连通域。细线模式关掉开运算后，
    # 大核高斯在图边缘的半核归一化会留下零散误报像素，靠 min_area 挡掉它们；
    # 若直接把 cleaned 当结果，这些像素会把 mask IoU 拉低到 0.35。
    # 默认参数下 cleaned 本就没有孤立噪点，因此原有实验数值逐位不变。
    return {
        "background": bg,
        "diff": diff,
        "candidates": cand,
        "bridged": bridged,
        "cleaned": cleaned,
        "pred_mask": labels > 0,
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
        "cleaned": cleaned,
        "pred_mask": labels > 0,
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

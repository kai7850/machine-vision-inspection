"""
表面缺陷检测实验
=================

两组实验：

1. 6 档噪声下，对比「局部背景抑制」与「全局阈值基线」，输出鲁棒性曲线、
   检测叠加图；
2. 1 px 细长断裂划痕的消融：默认参数 / 关开运算 / 闭运算桥接 /
   扩展连通邻接半径，逐项报 F1 与 mask IoU。

为了对基线公平，基线在每个噪声档位会扫描一组阈值取 F1 最好的那个；
本方法参数全程固定。所有结果写入 metrics.json，用法：

    python run_experiments.py
"""

from __future__ import annotations

import json
import os
from typing import Dict, List

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vision import (synth_surface, detect, detect_global_threshold, evaluate,
                    BROKEN_SCRATCH_DEFECTS)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
SEED = 42
NOISE_LEVELS = [0.005, 0.01, 0.02, 0.035, 0.05, 0.08]
BASELINE_THRS = [0.05, 0.07, 0.09, 0.11, 0.14, 0.18, 0.22]
PARAMS = {"sigma_bg": 45.0, "thr": 0.06, "open_k": 3, "min_area": 25}

# 断裂消融：同一张合成图、同一组背景/阈值参数，只改形态学与连通规则开关。
BROKEN_NOISE = 0.02
BROKEN_CONFIGS = [
    ("A 默认（open_k=3）",             {}),
    ("B 只关开运算",                   {"open_k": 1}),
    ("C 闭运算桥接 close_k=3",         {"open_k": 1, "close_k": 3}),
    ("D 连通半径 link_radius=2",       {"open_k": 1, "link_radius": 2}),
    ("E 连通半径 link_radius=3",       {"open_k": 1, "link_radius": 3}),
    ("F 闭运算+连通半径",              {"open_k": 1, "close_k": 3, "link_radius": 3}),
]


def run_one(sigma: float) -> Dict:
    """单个噪声档位。返回两种方法的最优结果与可视化用的图像。"""
    image, gt, _ = synth_surface(noise_sigma=sigma, seed=SEED)

    ours = detect(image, **PARAMS)
    ours_metrics = evaluate(gt, ours)

    best_base, best_thr, best_metrics = None, None, None
    for thr in BASELINE_THRS:
        r = detect_global_threshold(image, thr=thr,
                                    open_k=PARAMS["open_k"],
                                    min_area=PARAMS["min_area"])
        m = evaluate(gt, r)
        if best_metrics is None or m["f1"] > best_metrics["f1"]:
            best_base, best_thr, best_metrics = r, thr, m

    return {
        "noise_sigma": sigma,
        "ours": ours_metrics,
        "baseline": best_metrics,
        "baseline_best_thr": best_thr,
        "_image": image,
        "_gt": gt,
        "_ours_mask": ours["pred_mask"],
        "_baseline_mask": best_base["pred_mask"],
    }


def run_broken_case() -> Dict:
    """同一张带 1 px 断口的细线图，逐项开关形态学与连通规则。"""
    image, gt, _ = synth_surface(defects=BROKEN_SCRATCH_DEFECTS,
                                 noise_sigma=BROKEN_NOISE, seed=SEED)
    rows = []
    for name, kw in BROKEN_CONFIGS:
        r = detect(image, **kw)
        rows.append({"config": name, "params": kw,
                     "metrics": evaluate(gt, r), "_mask": r["pred_mask"]})
    return {"noise_sigma": BROKEN_NOISE, "gt_pixels": int(gt.sum()),
            "configs": rows, "_image": image, "_gt": gt}


def plot_broken_case(case: Dict, path: str) -> None:
    """2x3 局部放大图：原图 / 真值 / 四种配置的检出叠加。"""
    crop = (slice(50, 115), slice(25, 295))   # 只截细线所在带，1 px 线才看得清
    img, gt = case["_image"][crop], case["_gt"][crop]
    by_name = {r["config"]: r for r in case["configs"]}
    picks = [
        (img, "Noisy surface (1 px broken line)", "gray"),
        (gt, "Ground truth (continuous)", "gray"),
        (_overlay(img, by_name["A 默认（open_k=3）"]["_mask"][crop]),
         "A default  F1=%.2f" % by_name["A 默认（open_k=3）"]["metrics"]["f1"], None),
        (_overlay(img, by_name["B 只关开运算"]["_mask"][crop]),
         "B open_k=1  F1=%.2f" % by_name["B 只关开运算"]["metrics"]["f1"], None),
        (_overlay(img, by_name["C 闭运算桥接 close_k=3"]["_mask"][crop]),
         "C close_k=3  F1=%.2f" % by_name["C 闭运算桥接 close_k=3"]["metrics"]["f1"], None),
        (_overlay(img, by_name["E 连通半径 link_radius=3"]["_mask"][crop]),
         "E link_radius=3  F1=%.2f" %
         by_name["E 连通半径 link_radius=3"]["metrics"]["f1"], None),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 5.4))
    for ax, (data, title, cmap) in zip(axes.ravel(), picks):
        ax.imshow(data, cmap=cmap, interpolation="nearest",
                  vmin=0 if cmap else None, vmax=1 if cmap else None)
        ax.set_title(title, fontsize=10)
        if title.startswith("A default"):
            ax.text(0.5, 0.08, "no detection", transform=ax.transAxes,
                    ha="center", color="white", fontsize=9,
                    bbox=dict(facecolor="black", alpha=0.55, pad=3))
        ax.axis("off")
    fig.suptitle("1 px broken scratch: morphology vs connectivity (noise sigma = %.3f)"
                 % case["noise_sigma"], fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_robustness(rows: List[Dict], path: str) -> None:
    x = [r["noise_sigma"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1))
    for ax, key, title in zip(axes, ["f1", "mask_iou"],
                              ["Detection F1", "Mask IoU"]):
        ax.plot(x, [r["ours"][key] for r in rows], "o-", color="#c0392b",
                lw=1.8, label="Local background (ours)")
        ax.plot(x, [r["baseline"][key] for r in rows], "s--", color="#2980b9",
                lw=1.8, label="Global threshold (best thr)")
        ax.set_xlabel("noise sigma")
        ax.set_ylabel(key)
        ax.set_title("%s vs noise" % title)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
    fig.suptitle("Robustness to image noise (baseline threshold tuned per level)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    rgb = np.dstack([image, image, image])
    out = rgb.copy()
    out[mask] = [0.92, 0.20, 0.20]
    return out


def plot_examples(row: Dict, path: str) -> None:
    """四联图：原图 / 真值 / 本方法 / 基线。"""
    img, gt = row["_image"], row["_gt"]
    items = [
        (img, "Noisy surface", "gray"),
        (gt, "Ground truth", "gray"),
        (_overlay(img, row["_ours_mask"]),
         "Ours  F1=%.2f" % row["ours"]["f1"], None),
        (_overlay(img, row["_baseline_mask"]),
         "Baseline  F1=%.2f" % row["baseline"]["f1"], None),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.6))
    for ax, (data, title, cmap) in zip(axes, items):
        ax.imshow(data, cmap=cmap, vmin=0 if cmap else None,
                  vmax=1 if cmap else None)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle("Detection example at noise sigma = %.3f" % row["noise_sigma"],
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    os.makedirs(RESULTS, exist_ok=True)
    rows = [run_one(s) for s in NOISE_LEVELS]
    broken = run_broken_case()

    print("=" * 92)
    print("表面缺陷检测：局部背景抑制 vs 全局阈值（基线每档取最优阈值）")
    print("=" * 92)
    print("  %-10s | %-28s | %-28s | %s" %
          ("噪声", "本方法 F1 / IoU / FP / FN", "基线 F1 / IoU / FP / FN", "基线阈值"))
    print("-" * 92)
    for r in rows:
        o, b = r["ours"], r["baseline"]
        print("  %-10.3f | %.2f / %.2f / %2d / %2d%9s| %.2f / %.2f / %2d / %2d%9s| %.2f" %
              (r["noise_sigma"], o["f1"], o["mask_iou"], o["fp"], o["fn"], "",
               b["f1"], b["mask_iou"], b["fp"], b["fn"], "",
               r["baseline_best_thr"]))
    print()
    print("说明：FP 为误报框数，FN 为漏检缺陷数；真值共 %d 个缺陷。" %
          rows[0]["ours"]["n_gt"])

    print()
    print("=" * 92)
    print("1 px 细长断裂划痕消融（噪声 sigma=%.3f，真值 %d px 连续线）" %
          (broken["noise_sigma"], broken["gt_pixels"]))
    print("=" * 92)
    print("  %-30s | %-8s | %-8s | %s" %
          ("配置", "F1", "mask IoU", "TP / FP / FN / 检出数"))
    print("-" * 92)
    for r in broken["configs"]:
        m = r["metrics"]
        print("  %-30s | %.2f     | %.4f   | %d / %d / %d / %d" %
              (r["config"], m["f1"], m["mask_iou"],
               m["tp"], m["fp"], m["fn"], m["n_pred"]))
    print("\n说明：断口只从成像里挖掉，真值仍是连续一条；bbox IoU>=0.3 才算命中，"
          "所以碎成多段时分割再准也拿不到 TP。")

    clean = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    broken_clean = {
        "noise_sigma": broken["noise_sigma"],
        "gt_pixels": broken["gt_pixels"],
        "note": "断口只从成像里挖掉，真值仍是连续一条；同一张图逐项开关形态学与连通规则",
        "configs": [{"config": r["config"], "params": r["params"],
                     "metrics": r["metrics"]} for r in broken["configs"]],
    }
    payload = {
        "description": "表面缺陷检测：6 档噪声对比 + 1 px 断裂划痕消融",
        "seed": SEED,
        "image_shape": [240, 320],
        "params_ours": PARAMS,
        "baseline_thresholds_scanned": BASELINE_THRS,
        "note": "合成灰度图；基线在每个噪声档位扫描阈值取 F1 最优，本方法参数固定；断裂实验见 broken_scratch",
        "results": clean,
        "broken_scratch": broken_clean,
    }
    with open(os.path.join(RESULTS, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    plot_robustness(rows, os.path.join(RESULTS, "fig_robustness.png"))
    mid = rows[len(rows) // 2]
    plot_examples(mid, os.path.join(RESULTS, "fig_detection.png"))
    plot_broken_case(broken, os.path.join(RESULTS, "fig_broken_scratch.png"))
    print("\n结果已写入 results/ : metrics.json, fig_robustness.png, "
          "fig_detection.png, fig_broken_scratch.png")


if __name__ == "__main__":
    main()

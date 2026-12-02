"""最小示例：合成带缺陷的表面图（含 1 px 断裂细线），跑检测并打印评估指标。"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vision import (synth_surface, detect, evaluate, detect_global_threshold,
                    BROKEN_SCRATCH_DEFECTS)

image, gt, specs = synth_surface(noise_sigma=0.02, seed=42)
print("图幅：%s，真值缺陷 %d 处，噪声 sigma=0.02" % (image.shape, len(specs)))

ours = detect(image)
m = evaluate(gt, ours)
print("局部背景抑制：检出 %d 个，TP=%d FP=%d FN=%d，F1=%.2f，IoU=%.2f"
      % (m["n_pred"], m["tp"], m["fp"], m["fn"], m["f1"], m["mask_iou"]))

base = detect_global_threshold(image, thr=0.09)
b = evaluate(gt, base)
print("全局阈值基线：检出 %d 个，TP=%d FP=%d FN=%d，F1=%.2f，IoU=%.2f"
      % (b["n_pred"], b["tp"], b["fp"], b["fn"], b["f1"], b["mask_iou"]))

# 1 px 断裂细线：默认参数会被 3x3 开运算抹掉，关开运算 + 扩展连通邻接才能并回一条
image2, gt2, _ = synth_surface(defects=BROKEN_SCRATCH_DEFECTS,
                               noise_sigma=0.02, seed=42)
m0 = evaluate(gt2, detect(image2))
m1 = evaluate(gt2, detect(image2, open_k=1, link_radius=3))
print()
print("1 px 断裂细线：默认 F1=%.2f（检出 %d 处）→ open_k=1 + link_radius=3 后 F1=%.2f（检出 %d 处）"
      % (m0["f1"], m0["n_pred"], m1["f1"], m1["n_pred"]))

"""最小示例：合成一张带缺陷的表面图，跑检测并打印评估指标。"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vision import synth_surface, detect, evaluate, detect_global_threshold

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

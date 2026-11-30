"""vision.py 单元测试：合成数据、图像操作、连通域、检测器与指标。"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vision import (  # noqa: E402
    synth_surface, gaussian_blur, erode, dilate, opening,
    connected_components, detect, detect_global_threshold,
    bbox_iou, mask_iou, mask_dice, match_detections, evaluate,
)


class TestSynth(unittest.TestCase):
    def test_shape_and_range(self):
        img, gt, specs = synth_surface(shape=(120, 160), seed=1)
        self.assertEqual(img.shape, (120, 160))
        self.assertEqual(gt.shape, (120, 160))
        self.assertGreaterEqual(img.min(), 0.0)
        self.assertLessEqual(img.max(), 1.0)
        self.assertEqual(len(specs), 4)

    def test_reproducible(self):
        a, ga, _ = synth_surface(shape=(80, 100), seed=5, noise_sigma=0.03)
        b, gb, _ = synth_surface(shape=(80, 100), seed=5, noise_sigma=0.03)
        c, _, _ = synth_surface(shape=(80, 100), seed=6, noise_sigma=0.03)
        self.assertTrue(np.array_equal(a, b))
        self.assertTrue(np.array_equal(ga, gb))
        self.assertFalse(np.array_equal(a, c))

    def test_no_defects_means_empty_gt(self):
        _, gt, _ = synth_surface(shape=(80, 100), defects=[], noise_sigma=0.0)
        self.assertFalse(gt.any())

    def test_defect_centers_are_in_gt(self):
        specs = [{"kind": "dark", "center": (40, 50), "radius": 8, "amp": -0.25}]
        _, gt, _ = synth_surface(shape=(100, 100), defects=specs, noise_sigma=0.0)
        self.assertTrue(gt[50, 40])

    def test_unknown_defect_rejected(self):
        with self.assertRaises(ValueError):
            synth_surface(defects=[{"kind": "weird"}], noise_sigma=0.0)


class TestFilters(unittest.TestCase):
    def test_blur_preserves_constant(self):
        x = np.full((30, 30), 0.7)
        self.assertTrue(np.allclose(gaussian_blur(x, 3.0), 0.7))

    def test_blur_reduces_noise_energy(self):
        rng = np.random.default_rng(0)
        x = 0.5 + rng.normal(0, 0.1, size=(60, 60))
        self.assertLess(np.std(gaussian_blur(x, 2.0)), np.std(x))

    def test_blur_separability_shape(self):
        self.assertEqual(gaussian_blur(np.zeros((17, 23)), 2.0).shape, (17, 23))

    def test_erode_dilate_on_small_mask(self):
        m = np.zeros((7, 7), bool)
        m[2:5, 2:5] = True
        self.assertEqual(erode(m, 3).sum(), 1)       # 3x3 方块腐蚀成中心 1 点
        self.assertEqual(dilate(m, 3).sum(), 25)     # 膨胀成 5x5
        self.assertEqual(opening(m, 3).sum(), 9)     # 方阵开运算不变

    def test_opening_removes_isolated_pixel(self):
        m = np.zeros((9, 9), bool)
        m[4, 4] = True
        self.assertFalse(opening(m, 3).any())

    def test_opening_never_increases_area(self):
        rng = np.random.default_rng(1)
        m = rng.random((40, 40)) > 0.85
        self.assertLessEqual(opening(m, 3).sum(), m.sum())


class TestComponents(unittest.TestCase):
    def test_two_separated_blocks(self):
        m = np.zeros((10, 12), bool)
        m[2:4, 2:4] = True
        m[6:9, 8:11] = True
        labels, comps = connected_components(m)
        self.assertEqual(len(comps), 2)
        self.assertEqual(sorted(c["area"] for c in comps), [4, 9])
        self.assertEqual(labels.max(), 2)

    def test_connectivity_4_vs_8(self):
        m = np.zeros((5, 5), bool)
        m[1, 1] = True
        m[2, 2] = True
        _, c4 = connected_components(m, connectivity=4)
        _, c8 = connected_components(m, connectivity=8)
        self.assertEqual(len(c4), 2)
        self.assertEqual(len(c8), 1)

    def test_min_area_filter(self):
        m = np.zeros((8, 8), bool)
        m[1, 1] = True
        m[4:7, 4:7] = True
        _, comps = connected_components(m, min_area=5)
        self.assertEqual(len(comps), 1)
        self.assertEqual(comps[0]["area"], 9)

    def test_bbox_and_centroid(self):
        m = np.zeros((10, 10), bool)
        m[3:6, 4:8] = True
        _, comps = connected_components(m)
        self.assertEqual(comps[0]["bbox"], (4, 3, 8, 6))
        self.assertAlmostEqual(comps[0]["centroid"][0], 5.5)

    def test_bad_connectivity(self):
        with self.assertRaises(ValueError):
            connected_components(np.zeros((3, 3), bool), connectivity=6)


class TestMetrics(unittest.TestCase):
    def test_bbox_iou_edges(self):
        self.assertAlmostEqual(bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertEqual(bbox_iou((0, 0, 5, 5), (10, 10, 15, 15)), 0.0)

    def test_mask_iou_dice(self):
        a = np.zeros((5, 5), bool); a[1:4, 1:4] = True
        self.assertAlmostEqual(mask_iou(a, a), 1.0)
        self.assertAlmostEqual(mask_dice(a, a), 1.0)
        b = np.zeros((5, 5), bool); b[0, 0] = True
        self.assertEqual(mask_iou(a, b), 0.0)
        both = np.zeros((5, 5), bool)
        self.assertEqual(mask_iou(both, both), 1.0)

    def test_match_counts(self):
        gt = [{"bbox": (0, 0, 10, 10), "area": 100, "centroid": (5, 5)}]
        pred = [{"bbox": (1, 1, 11, 11), "area": 100, "centroid": (6, 6)},
                {"bbox": (50, 50, 60, 60), "area": 100, "centroid": (55, 55)}]
        r = match_detections(gt, pred, iou_thr=0.3)
        self.assertEqual((r["tp"], r["fp"], r["fn"]), (1, 1, 0))

    def test_perfect_detection_f1_is_one(self):
        m = np.zeros((40, 40), bool); m[10:20, 10:20] = True
        result = {"pred_mask": m.copy(),
                  "detections": connected_components(m, min_area=1)[1]}
        r = evaluate(m, result)
        self.assertAlmostEqual(r["f1"], 1.0)
        self.assertAlmostEqual(r["mask_iou"], 1.0)


class TestDetector(unittest.TestCase):
    def test_clean_background_no_false_positive(self):
        img, _, _ = synth_surface(shape=(120, 160), defects=[], noise_sigma=0.0)
        r = detect(img)
        self.assertEqual(len(r["detections"]), 0)

    def test_detects_all_defects_at_low_noise(self):
        img, gt, _ = synth_surface(shape=(240, 320), noise_sigma=0.01, seed=42)
        r = detect(img)
        m = evaluate(gt, r)
        self.assertEqual(m["tp"], m["n_gt"])
        self.assertGreaterEqual(m["f1"], 0.85)

    def test_background_estimate_removes_gradient(self):
        """局部背景估计应把线性光照梯度基本减掉，且不产生误报。"""
        img, _, _ = synth_surface(shape=(240, 320), defects=[], noise_sigma=0.0)
        r = detect(img)
        global_dev = float(np.abs(img - img.mean()).max())
        self.assertLess(r["diff"].max(), global_dev * 0.5)
        self.assertEqual(len(r["detections"]), 0)

    def test_gradient_scales_with_parameter(self):
        """gradient 参数应线性放大光照不均（用于强弱对照实验）。"""
        weak, _, _ = synth_surface(defects=[], noise_sigma=0.0, gradient=0.0)
        strong, _, _ = synth_surface(defects=[], noise_sigma=0.0, gradient=1.0)
        self.assertLess(np.abs(weak - weak.mean()).max(), 0.02)
        self.assertGreater(np.abs(strong - strong.mean()).max(), 0.08)

    def test_detect_returns_intermediates(self):
        img, _, _ = synth_surface(shape=(80, 100), noise_sigma=0.01)
        r = detect(img)
        for key in ("background", "diff", "candidates", "pred_mask", "labels", "detections"):
            self.assertIn(key, r)
        self.assertEqual(r["background"].shape, img.shape)


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Overlapping defect classes must retain their own geometry and votes."""
import unittest
import numpy as np
from classwise import classwise_fusion, classwise_ensemble_candidates


class ClasswiseTests(unittest.TestCase):
    def test_overlapping_classes_keep_independent_boxes_and_scores(self):
        first = [(np.array([[20, 30, 60, 70]], np.float32), np.array([.9], np.float32), 0),
                 (np.array([[22, 30, 62, 70]], np.float32), np.array([.8], np.float32), 1)]
        second = [(np.array([[21, 30, 61, 70]], np.float32), np.array([.7], np.float32), 0),
                  (np.array([[23, 30, 63, 70]], np.float32), np.array([.6], np.float32), 1)]
        boxes, scores = classwise_fusion([first, second])
        np.testing.assert_allclose(boxes, [[20.4375, 30, 60.4375, 70],
                                          [22+3/7, 30, 62+3/7, 70]], atol=1e-5)
        np.testing.assert_allclose(scores[:, :2], [[.8, 0], [0, .7]], atol=1e-6)

    def test_missing_views_reduce_confidence_and_empty_views_remain_empty(self):
        view = [(np.array([[20, 30, 60, 70]], np.float32), np.array([.9], np.float32), 0)]
        _, scores = classwise_fusion([view, []])
        self.assertAlmostEqual(float(scores[0, 0]), .45, places=6)
        boxes, scores = classwise_fusion([[], []])
        self.assertEqual((boxes.shape, scores.shape), ((0, 4), (0, 8)))
        with self.assertRaises(ValueError):
            classwise_ensemble_candidates(np.zeros((300, 300, 3), np.uint8), [])


if __name__ == '__main__':
    unittest.main()

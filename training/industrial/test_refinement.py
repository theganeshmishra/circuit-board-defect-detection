"""Regression checks for ROI geometry and detection evaluation."""
import unittest
import importlib.util

import numpy as np

TRAINING_AVAILABLE = all(importlib.util.find_spec(name) is not None
                         for name in ['torch', 'torchvision', 'ultralytics', 'yaml'])
if TRAINING_AVAILABLE:
    from refine_classifier import crop, detections, evaluate


@unittest.skipUnless(TRAINING_AVAILABLE, 'Requires the separate training environment.')
class RefinementTests(unittest.TestCase):
    def test_exactly_six_proposals_are_not_treated_as_end_to_end_output(self):
        boxes = np.array([[i*20, 10, i*20+10, 20] for i in range(6)], np.float32)
        scores = np.zeros((6, 8), np.float32)
        scores[:, 0] = np.linspace(.9, .8, 6)
        result = detections(boxes, scores)
        self.assertEqual(result.shape, (6, 6))
        np.testing.assert_allclose(result[:, :4], boxes)
        np.testing.assert_array_equal(result[:, 5], 0)

    def test_duplicate_predictions_do_not_count_twice(self):
        box = np.array([[30, 30, 60, 60]], np.float32)
        sample = {'boxes': np.repeat(box, 2, axis=0),
                  'scores': np.zeros((2, 8), np.float32),
                  'classes': np.array([0]), 'truth': box}
        sample['scores'][:, 0] = [.9, .8]
        score = evaluate([sample])
        self.assertGreater(score['mAP50'], .99)
        self.assertGreater(score['mAP50_95'], .99)

    def test_roi_context_clips_at_image_boundary_and_preserves_rgb_order(self):
        image = np.zeros((300, 300, 3), np.uint8)
        image[:] = [10, 20, 30]
        patch = crop(image, np.array([-5, -5, 15, 15], np.float32))
        self.assertEqual(patch.shape, (3, 128, 128))
        np.testing.assert_array_equal(patch[:, 0, 0], [30, 20, 10])


if __name__ == '__main__':
    unittest.main()

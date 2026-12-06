"""Check one-to-one class matching, empty detections and AP boundaries."""
import unittest
import numpy as np
from deeppcb_detector import match_detections, average_precision


class DeepPCBTests(unittest.TestCase):
    def test_duplicate_predictions_cannot_claim_one_target_twice(self):
        predictions = np.array([[0, 0, 20, 20, .9, 0], [0, 0, 20, 20, .8, 0]], np.float32)
        correct = match_detections(predictions, np.array([[0, 0, 20, 20]]), np.array([0]))
        self.assertTrue(correct[0].all())
        self.assertFalse(correct[1].any())

    def test_wrong_class_is_not_a_true_positive(self):
        predictions = np.array([[0, 0, 20, 20, .9, 1]], np.float32)
        self.assertFalse(match_detections(predictions, np.array([[0, 0, 20, 20]]), np.array([0])).any())

    def test_empty_predictions_remain_valid(self):
        self.assertEqual(match_detections(np.empty((0, 6)), np.array([[0, 0, 20, 20]]), np.array([0])).shape, (0, 10))
        ap = average_precision(np.empty((0, 10), bool), np.array([]), np.array([]), np.arange(6))
        np.testing.assert_array_equal(ap, np.zeros((6, 10)))

    def test_perfect_rankings_match_the_interpolated_ap_convention(self):
        classes = np.arange(6)
        ap = average_precision(np.ones((6, 10), bool), np.full(6, .9), classes, classes)
        np.testing.assert_allclose(ap, .995, atol=1e-12)


if __name__ == '__main__':
    unittest.main()

"""Check matching and AP rules in both the notebook and standalone evaluator."""
import ast
import json
from pathlib import Path
import unittest
import numpy as np
from deeppcb_detector import match_detections, average_precision, reference_statistics


def notebook_metrics():
    """Load only metric helpers; do not execute setup, downloads or model data."""
    path = Path(__file__).resolve().parents[1]/'Circuit Board Defect Detection.ipynb'
    notebook = json.loads(path.read_text())
    scope = {'np': np}
    names = {'overlap_matrix', 'match_detections', 'average_precision'}
    for cell in notebook['cells']:
        source = ''.join(cell['source'])
        if cell['cell_type'] != 'code' or len(source) > 100000:
            continue
        for node in ast.parse(source).body:
            helper = isinstance(node, ast.FunctionDef) and node.name in names
            levels = isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == 'IOU_LEVELS' for target in node.targets)
            if helper or levels:
                exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), scope)
    return scope


class DeepPCBTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.implementations = {
            'script': {'match_detections': match_detections, 'average_precision': average_precision},
            'notebook': notebook_metrics(),
        }

    def test_duplicate_predictions_cannot_claim_one_target_twice(self):
        predictions = np.array([[0, 0, 20, 20, .9, 0], [0, 0, 20, 20, .8, 0]], np.float32)
        for name, functions in self.implementations.items():
            with self.subTest(implementation=name):
                correct = functions['match_detections'](predictions, np.array([[0, 0, 20, 20]]), np.array([0]))
                self.assertTrue(correct[0].all())
                self.assertFalse(correct[1].any())

    def test_wrong_class_is_not_a_true_positive(self):
        predictions = np.array([[0, 0, 20, 20, .9, 1]], np.float32)
        for name, functions in self.implementations.items():
            with self.subTest(implementation=name):
                correct = functions['match_detections'](predictions, np.array([[0, 0, 20, 20]]), np.array([0]))
                self.assertFalse(correct.any())

    def test_empty_predictions_remain_valid(self):
        for name, functions in self.implementations.items():
            with self.subTest(implementation=name):
                correct = functions['match_detections'](np.empty((0, 6)), np.array([[0, 0, 20, 20]]), np.array([0]))
                self.assertEqual(correct.shape, (0, 10))
                ap = functions['average_precision'](np.empty((0, 10), bool), np.array([]), np.array([]), np.arange(6))
                np.testing.assert_array_equal(ap, np.zeros((6, 10)))

    def test_perfect_rankings_match_the_interpolated_ap_convention(self):
        classes = np.arange(6)
        for name, functions in self.implementations.items():
            with self.subTest(implementation=name):
                ap = functions['average_precision'](np.ones((6, 10), bool), np.full(6, .9), classes, classes)
                np.testing.assert_allclose(ap, .995, atol=1e-12)

    def test_normal_reference_alarms_use_an_image_rate(self):
        result = reference_statistics([0, 2, 0, 1])
        self.assertEqual(result['images'], 4)
        self.assertEqual(result['images_with_alarms'], 2)
        self.assertEqual(result['predicted_boxes'], 3)
        self.assertEqual(result['false_alarm_image_rate'], .5)

    def test_normal_reference_statistics_reject_invalid_counts(self):
        for counts in [[], [-1], [[0, 1]]]:
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                reference_statistics(counts)


if __name__ == '__main__':
    unittest.main()

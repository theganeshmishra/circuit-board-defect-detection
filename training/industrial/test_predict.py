"""Check class-aware suppression, geometry and input validation without PyTorch."""

import unittest

import numpy as np

from predict_onnx import predict_industrial


class FixedNetwork:
    def __init__(self, rows):
        self.output = np.asarray(rows, dtype=np.float32).T[None]

    def setInput(self, blob):
        self.blob = blob

    def forward(self):
        return self.output


class PredictionTests(unittest.TestCase):
    def test_overlapping_different_classes_survive(self):
        network = FixedNetwork([
            [160, 160, 80, 80, .9, 0, 0, 0, 0, 0, 0, 0],
            [161, 161, 80, 80, .7, 0, 0, 0, 0, 0, 0, 0],
            [160, 160, 80, 80, 0, .8, 0, 0, 0, 0, 0, 0],
        ])
        image = np.zeros((300, 300, 3), dtype=np.uint8)
        image[:, :, 2] = 255  # BGR red must become RGB channel zero.
        predictions = predict_industrial(image, network)
        self.assertEqual(predictions.shape, (2, 6))
        np.testing.assert_array_equal(predictions[:, 5], [0, 1])
        np.testing.assert_allclose(predictions[0, :4], [112.5, 112.5, 187.5, 187.5])
        self.assertEqual(network.blob.shape, (1, 3, 320, 320))
        self.assertAlmostEqual(float(network.blob[0, 0, 0, 0]), 1.0)

    def test_no_confident_detection_is_empty(self):
        network = FixedNetwork([[160, 160, 80, 80] + [.01] * 8])
        self.assertEqual(predict_industrial(np.zeros((300, 300, 3), np.uint8), network).shape, (0, 6))

    def test_invalid_image_or_model_is_rejected(self):
        network = FixedNetwork([[160, 160, 80, 80] + [.9] * 6])
        with self.assertRaises(ValueError):
            predict_industrial(np.zeros((640, 640, 3), np.uint8), network)
        with self.assertRaises(ValueError):
            predict_industrial(np.zeros((300, 300, 3), np.uint8), network)


if __name__ == "__main__":
    unittest.main()

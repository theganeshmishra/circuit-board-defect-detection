"""Geometry and fusion tests requiring only OpenCV and NumPy."""
import unittest
import numpy as np
from multiview import PROTOCOLS, final_detections, fuse, inverse_boxes, transform, view_candidates, predict_ensemble


class MultiviewTests(unittest.TestCase):
    def test_every_transformed_box_maps_back_to_the_original_pixels(self):
        image = np.zeros((300, 300, 3), np.uint8)
        image[40:80, 20:60] = 255
        for view in PROTOCOLS['dihedral']:
            y, x = np.nonzero(transform(image, view)[:, :, 0])
            transformed = np.array([[x.min(), y.min(), x.max()+1, y.max()+1]], np.float32)
            np.testing.assert_allclose(inverse_boxes(transformed, view), [[20, 40, 60, 80]])

    def test_one_view_cannot_cast_two_votes_for_the_same_region(self):
        boxes = np.array([[20, 30, 60, 70], [20, 30, 60, 70]], np.float32)
        scores = np.zeros((2, 8), np.float32); scores[:, 0] = [.9, .8]
        _, fused = fuse([(boxes, scores), (np.empty((0, 4)), np.empty((0, 8)))])
        self.assertEqual(fused.shape, (1, 8))
        self.assertAlmostEqual(float(fused[0, 0]), .45, places=6)

    def test_fusion_averages_independent_views_and_keeps_different_labels(self):
        box = np.array([[20, 30, 60, 70]], np.float32)
        first = np.zeros((1, 8), np.float32); first[0, :2] = [.8, .7]
        second = np.zeros((1, 8), np.float32); second[0, :2] = [.6, .5]
        boxes, scores = fuse([(box, first), (box, second)])
        np.testing.assert_allclose(scores[0, :2], [.7, .6], rtol=1e-6)
        prediction = final_detections(boxes, scores)
        self.assertEqual(prediction.shape, (2, 6))
        np.testing.assert_array_equal(prediction[:, 5], [0, 1])

    def test_input_matches_the_original_validation_padding_and_rgb_order(self):
        class Network:
            def setInput(self, blob): self.blob = blob
            def forward(self):
                values = np.zeros((1, 12, 1), np.float32)
                values[0, :4, 0] = [176, 176, 32, 32]
                values[0, 4, 0] = .9
                return values
        image = np.zeros((300, 300, 3), np.uint8); image[:] = [10, 20, 30]
        network = Network(); boxes, _ = view_candidates(image, network, 'identity')
        self.assertEqual(network.blob.shape, (1, 3, 352, 352))
        np.testing.assert_allclose(network.blob[0, :, 0, 0], np.repeat(114/255., 3), rtol=1e-6)
        np.testing.assert_allclose(network.blob[0, :, 100, 100], np.array([30, 20, 10])/255., rtol=1e-6)
        np.testing.assert_allclose(boxes, [[135, 135, 165, 165]])

    def test_higher_resolution_uses_the_same_original_image_coordinates(self):
        class Network:
            def setInput(self, blob): self.blob = blob
            def forward(self):
                values = np.zeros((1, 12, 1), np.float32)
                values[0, :4, 0] = [224, 224, 41.6, 41.6]
                values[0, 4, 0] = .9
                return values
        image = np.zeros((300, 300, 3), np.uint8)
        network = Network(); boxes, _ = view_candidates(image, network, 'identity', resize=416)
        self.assertEqual(network.blob.shape, (1, 3, 448, 448))
        np.testing.assert_allclose(boxes, [[135, 135, 165, 165]], atol=1e-4)
        with self.assertRaises(ValueError):
            view_candidates(image, network, 'identity', resize=410)


    def test_ensemble_combines_different_resolutions_in_original_coordinates(self):
        class Network:
            def __init__(self, resize, left, confidence):
                self.resize, self.left, self.confidence, self.calls = resize, left, confidence, 0
            def setInput(self, blob):
                self.asserted_canvas = blob.shape[-1]
            def forward(self):
                left = self.left if self.calls % 2 == 0 else 300-self.left-40
                self.calls += 1
                values = np.zeros((1, 12, 1), np.float32)
                values[0, :4, 0] = [(left+20)*self.resize/300+16,
                                        50*self.resize/300+16,
                                        40*self.resize/300, 40*self.resize/300]
                values[0, 4, 0] = self.confidence
                return values
        first, second = Network(320, 20, .8), Network(416, 22, .6)
        prediction = predict_ensemble(np.zeros((300, 300, 3), np.uint8),
                                      [(first, 320), (second, 416)])
        np.testing.assert_allclose(prediction, [[20+6/7, 30, 60+6/7, 70, .7, 0]], atol=1e-4)
        self.assertEqual((first.asserted_canvas, second.asserted_canvas), (352, 448))


if __name__ == '__main__': unittest.main()

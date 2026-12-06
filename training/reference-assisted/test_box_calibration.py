"""Box calibration must preserve identity and reject validation tradeoffs."""
import unittest
try:
    import torch
    from reference_box_calibration import scale_boxes, select_factors
    AVAILABLE = True
except ModuleNotFoundError:
    AVAILABLE = False


@unittest.skipUnless(AVAILABLE, 'Requires the separate training environment.')
class CalibrationTests(unittest.TestCase):
    def test_identity_is_exact_and_only_selected_box_geometry_changes(self):
        prediction = {'bboxes': torch.tensor([[10., 20., 30., 60.], [-4., 8., 8., 16.]]),
                      'cls': torch.tensor([0., 1.]), 'conf': torch.tensor([.7, .8]),
                      'extra': torch.empty(2, 0)}
        identity = scale_boxes(prediction, [1.]*6)
        self.assertTrue(torch.equal(identity['bboxes'], prediction['bboxes']))
        scaled = scale_boxes(prediction, [1., 2., 1., 1., 1., 1.])
        torch.testing.assert_close(scaled['bboxes'], torch.tensor([[10., 20., 30., 60.], [-10., 4., 14., 20.]]))
        self.assertTrue(torch.equal(scaled['conf'], prediction['conf']))
        self.assertTrue(torch.equal(prediction['bboxes'][1], torch.tensor([-4., 8., 8., 16.])))

    def test_factor_selection_rejects_either_metric_decreasing_and_breaks_ties_near_one(self):
        def record(first, second):
            return {'per_class': [{'id': 0, 'AP50': first[0], 'AP50_95': first[1]},
                                  {'id': 1, 'AP50': second[0], 'AP50_95': second[1]}]}
        comparisons = {'1.0': record((.5, .3), (.5, .3)),
                       '0.75': record((.6, .4), (.7, .2)),
                       '1.5': record((.6, .4), (.49, .5))}
        self.assertEqual(select_factors(comparisons), [.75, 1., 1., 1., 1., 1.])


if __name__ == '__main__':
    unittest.main()

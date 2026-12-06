"""The adaptive rule must use validation and preserve each class's chosen source."""
import unittest
try:
    import torch
    from reference_tta import choose_augmented_classes, mix_predictions
    AVAILABLE = True
except ModuleNotFoundError:
    AVAILABLE = False


@unittest.skipUnless(AVAILABLE, 'Requires the separate training environment.')
class AdaptiveTests(unittest.TestCase):
    def test_selection_uses_both_validation_metrics_and_ignores_test_fields(self):
        comparison = {
            'baseline_validation': {'per_class': [
                {'id': 0, 'AP50': .3, 'AP50_95': .2},
                {'id': 1, 'AP50': .4, 'AP50_95': .3},
                {'id': 2, 'AP50': .4, 'AP50_95': .3}]},
            'augmented_validation': {'per_class': [
                {'id': 0, 'AP50': .4, 'AP50_95': .3},
                {'id': 1, 'AP50': .5, 'AP50_95': .2},
                {'id': 2, 'AP50': .4, 'AP50_95': .5}]},
            'test': {'per_class': [{'id': 1, 'AP50': 1., 'AP50_95': 1.}]}}
        self.assertEqual(choose_augmented_classes(comparison), [0])

    def test_mixing_preserves_the_chosen_source_and_original_detection_limit(self):
        def rows(classes, confidence, starts):
            return {'cls': torch.tensor(classes, dtype=torch.float32),
                    'conf': torch.tensor(confidence),
                    'bboxes': torch.tensor([[x, x, x+10, x+10] for x in starts]),
                    'extra': torch.empty(len(classes), 0)}
        baseline = rows([0, 1, 4], [.9, .8, .7], [0, 20, 40])
        augmented = rows([0, 1, 4, 2, 3], [.95, .99, .98, .6, .55], [1, 21, 41, 60, 80])
        mixed = mix_predictions(baseline, augmented, [0, 2, 3])
        self.assertEqual(mixed['cls'].tolist(), [0, 1, 4, 2, 3])
        self.assertEqual(mixed['bboxes'][:, 0].tolist(), [1, 20, 40, 60, 80])
        limited = mix_predictions(baseline, augmented, [0, 2, 3], maximum=3)
        self.assertEqual(limited['cls'].tolist(), [0, 1, 4])
        self.assertEqual(limited['extra'].shape, (3, 0))


if __name__ == '__main__':
    unittest.main()

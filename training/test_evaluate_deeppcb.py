"""Keep all-image diagnostics distinct from the official 500-image test set."""
import io
import unittest
from zipfile import ZipFile
from evaluate_deeppcb import read_samples


class DatasetSelectionTests(unittest.TestCase):
    def archive(self, overlap=False):
        data = io.BytesIO()
        with ZipFile(data, 'w') as archive:
            archive.writestr('trainval.txt', '\n'.join(f'{i:04}.jpg labels/{i}.txt' for i in range(1000)))
            rows = [f'{i:04}.jpg labels/{i}.txt' for i in range(1000, 1500)]
            if overlap:
                rows[-1] = '0000.jpg labels/different.txt'
            archive.writestr('test.txt', '\n'.join(rows))
        data.seek(0)
        return ZipFile(data)

    def test_official_test_remains_500_while_all_contains_1500(self):
        with self.archive() as archive:
            test = read_samples(archive, '', 'test')
            all_images = read_samples(archive, '', 'all')
        self.assertEqual(len(test), 500)
        self.assertEqual(len(all_images), 1500)
        self.assertTrue(set(map(tuple, test)).issubset(set(map(tuple, all_images))))
        self.assertTrue(all(int(sample[0][:4]) >= 1000 for sample in test))

    def test_overlapping_images_are_rejected_even_with_different_labels(self):
        with self.archive(overlap=True) as archive, self.assertRaises(ValueError):
            read_samples(archive, '', 'all')

    def test_unknown_split_is_rejected(self):
        with self.archive() as archive, self.assertRaises(ValueError):
            read_samples(archive, '', 'training_as_test')

    def test_combined_count_cannot_hide_changed_official_split_sizes(self):
        data = io.BytesIO()
        with ZipFile(data, 'w') as archive:
            archive.writestr('trainval.txt', '\n'.join(f'{i:04}.jpg a.txt' for i in range(999)))
            archive.writestr('test.txt', '\n'.join(f'{i:04}.jpg a.txt' for i in range(999, 1500)))
        data.seek(0)
        with ZipFile(data) as archive, self.assertRaises(ValueError):
            read_samples(archive, '', 'all')


if __name__ == '__main__':
    unittest.main()

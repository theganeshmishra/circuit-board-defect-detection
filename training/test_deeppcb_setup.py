"""Check the notebook download without network access or image libraries."""
import ast
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock
from zipfile import BadZipFile, ZipFile


class DatasetDownloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        notebook = Path(__file__).resolve().parents[1] / "Circuit Board Defect Detection.ipynb"
        cells = json.loads(notebook.read_text())["cells"]
        source = next("".join(c["source"]) for c in cells
                      if c["cell_type"] == "code"
                      and "DATA_URL =" in "".join(c["source"]))
        nodes = [n for n in ast.parse(source).body
                 if isinstance(n, ast.If) and "ARCHIVE.exists" in ast.unparse(n.test)]
        assert len(nodes) == 1
        cls.download_code = compile(ast.Module(body=nodes, type_ignores=[]), str(notebook), "exec")
        buffer = io.BytesIO()
        with ZipFile(buffer, "w") as archive:
            archive.writestr("sample.txt", "complete dataset archive")
        cls.valid_archive = buffer.getvalue()

    def run_download(self, target, request):
        exec(self.download_code, {
            "ARCHIVE": target, "DATA_URL": "https://example.invalid/dataset.zip",
            "urlopen": request, "ZipFile": ZipFile, "BadZipFile": BadZipFile,
            "print": lambda *args, **kwargs: None,
        })

    def test_timeout_retries_and_publishes_complete_archive(self):
        request = Mock(side_effect=[TimeoutError("network stalled"), io.BytesIO(self.valid_archive)])
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "dataset.zip"
            self.run_download(target, request)
            self.assertEqual(target.read_bytes(), self.valid_archive)
            self.assertFalse(target.with_suffix(".download").exists())
        self.assertEqual(request.call_count, 2)
        self.assertTrue(all(call.kwargs["timeout"] == 30 for call in request.call_args_list))

    def test_cached_archive_skips_network(self):
        request = Mock(side_effect=AssertionError("cached data must not download again"))
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "dataset.zip"
            target.write_bytes(self.valid_archive)
            self.run_download(target, request)
            self.assertEqual(target.read_bytes(), self.valid_archive)
        request.assert_not_called()

    def test_corrupt_download_is_never_published(self):
        request = Mock(side_effect=lambda *args, **kwargs: io.BytesIO(b"truncated archive"))
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "dataset.zip"
            with self.assertRaisesRegex(RuntimeError, "Dataset download failed"):
                self.run_download(target, request)
            self.assertFalse(target.exists())
        self.assertEqual(request.call_count, 3)


if __name__ == "__main__":
    unittest.main()

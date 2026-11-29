import tempfile
import unittest
from pathlib import Path

from app import create_interface
from src.inference import MAX_UPLOAD, read_text


class InferenceTests(unittest.TestCase):
    def test_upload_overrides_pasted_text_and_accepts_utf8(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "article.txt"
            source.write_text("  Résumé  ", encoding="utf-8-sig")
            self.assertEqual(read_text("pasted text", source), "Résumé")
            source.write_bytes(b"x" * (MAX_UPLOAD + 1))
            with self.assertRaises(ValueError):
                read_text("", source)

    def test_gradio_uses_filepath(self):
        interface = create_interface("Synthetic test", lambda text, upload, length: text)
        self.assertEqual(interface.input_components[1].type, "filepath")
        self.assertEqual(interface("sample", None, "Short"), "sample")

"""qwen 列级 OCR 单元测试（不打真实 API）。"""

from __future__ import annotations

import os
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from qwen_ocr import (
    QwenColumnOCR,
    columnwise_qwen_enabled,
    qwen_orientation,
)


class ColumnwiseQwenConfigTests(unittest.TestCase):
    def test_local_engine_disables_qwen(self):
        with patch.dict(
            os.environ,
            {"COLUMNWISE_OCR_ENGINE": "local", "QWEN_API_KEY": "sk-test"},
            clear=False,
        ):
            self.assertFalse(columnwise_qwen_enabled("vertical-rtl"))

    def test_auto_enables_for_vertical_when_key_present(self):
        with patch.dict(
            os.environ,
            {"COLUMNWISE_OCR_ENGINE": "auto", "QWEN_API_KEY": "sk-test"},
            clear=False,
        ):
            self.assertTrue(columnwise_qwen_enabled("vertical-rtl"))

    def test_auto_also_covers_horizontal_masthead(self):
        """报头常标 horizontal-ltr，auto 仍应用 qwen（整页禁止，区域允许）。"""
        with patch.dict(
            os.environ,
            {"COLUMNWISE_OCR_ENGINE": "auto", "QWEN_API_KEY": "sk-test"},
            clear=False,
        ):
            self.assertTrue(columnwise_qwen_enabled("horizontal-ltr"))

    def test_default_orientation_is_vertical(self):
        with patch.dict(os.environ, {"COLUMNWISE_QWEN_ORIENTATION": ""}, clear=False):
            os.environ.pop("COLUMNWISE_QWEN_ORIENTATION", None)
            self.assertEqual("vertical", qwen_orientation())


class QwenColumnOCRTests(unittest.TestCase):
    def test_rejects_suspiciously_large_crop(self):
        engine = QwenColumnOCR.__new__(QwenColumnOCR)
        engine.client = MagicMock()
        engine.error = None
        engine.model = "qwen-vl-ocr"
        engine.orientation = "vertical"
        huge = np.zeros((2500, 2000, 3), dtype=np.uint8)
        with self.assertRaises(RuntimeError) as ctx:
            engine.recognize_crop(huge, direction="vertical-rtl")
        self.assertIn("整页", str(ctx.exception))

    def test_recognize_crop_returns_text_without_rotation_by_default(self):
        engine = QwenColumnOCR.__new__(QwenColumnOCR)
        engine.client = MagicMock()
        engine.error = None
        engine.model = "qwen-vl-ocr"
        engine.orientation = "vertical"
        engine._call_vision = MagicMock(return_value="京失守以後")
        crop = np.full((120, 40, 3), 255, dtype=np.uint8)
        result = engine.recognize_crop(crop, direction="vertical-rtl")
        self.assertEqual("京失守以後", result["full_text"])
        self.assertEqual(["qwen-vl-ocr"], result["engines"])
        self.assertEqual("vertical", result["orientation"])
        self.assertEqual(1, len(result["text_blocks"]))


if __name__ == "__main__":
    unittest.main()

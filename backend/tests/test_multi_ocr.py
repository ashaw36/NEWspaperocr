import unittest
from unittest.mock import Mock

from ai_service import UNCERTAIN_MARK
from ocr_engine import OCREngine, align_ocr_chars, simplify_to_traditional


class SimplifyToTraditionalTests(unittest.TestCase):
    def test_common_simplified_to_traditional(self):
        self.assertEqual("務國現時報場問題創會", simplify_to_traditional("务国现时报场问题创会"))
        self.assertEqual("現代週刊", simplify_to_traditional("现代週刊"))

    def test_preserves_uncertain_mark_and_punctuation(self):
        text = f"報{UNCERTAIN_MARK}紙，1945。"
        self.assertEqual(text, simplify_to_traditional(text))

    def test_traditional_unchanged(self):
        self.assertEqual("組織活動", simplify_to_traditional("組織活動"))

    def test_s2t_blocks_converts_text_and_chars(self):
        from ocr_engine import _s2t_blocks

        blocks = _s2t_blocks(
            [
                {
                    "text": "时报",
                    "chars": [
                        {"char": "时", "index": 0},
                        {"char": "报", "index": 1},
                    ],
                }
            ]
        )
        self.assertEqual("時報", blocks[0]["text"])
        self.assertEqual("時", blocks[0]["chars"][0]["char"])
        self.assertEqual("報", blocks[0]["chars"][1]["char"])


class AlignOcrCharsTests(unittest.TestCase):
    def test_identical_no_conflict(self):
        result = align_ocr_chars(
            "組織活動", "組織活動", name_a="rapid", name_b="paddle"
        )
        self.assertEqual(0, result["conflict_count"])
        self.assertEqual("組織活動", result["consensus_text"])

    def test_detects_char_conflict(self):
        result = align_ocr_chars("組織", "租酸", name_a="rapid", name_b="paddle")
        self.assertGreaterEqual(result["conflict_count"], 1)
        self.assertTrue(all(c.get("conflict") for c in result["conflicts"]))
        for conflict in result["conflicts"]:
            self.assertIn("candidates", conflict)
            self.assertEqual("low", conflict["confidence_hint"])

    def test_ignores_whitespace(self):
        result = align_ocr_chars("組 織", "組織", name_a="a", name_b="b")
        self.assertEqual(0, result["conflict_count"])


class RecognizeConsensusTests(unittest.TestCase):
    def test_without_secondary_returns_primary(self):
        engine = OCREngine.__new__(OCREngine)
        engine.backend = "rapidocr"
        engine.secondary_engine = None
        engine.secondary_backend = None
        engine.recognize = Mock(
            return_value={
                "full_text": "組織",
                "confidence": 0.9,
                "text_blocks": [],
                "quality": {"flags": []},
            }
        )
        result = engine.recognize_consensus("img", "horizontal-ltr")
        self.assertEqual(["rapidocr"], result["engines"])
        self.assertEqual([], result["conflicts"])
        self.assertEqual("組織", result["full_text"])

    def test_with_secondary_marks_conflicts(self):
        engine = OCREngine.__new__(OCREngine)
        engine.backend = "rapidocr"
        engine.secondary_backend = "paddleocr"
        secondary = Mock()
        secondary.recognize = Mock(
            return_value={"full_text": "租酸", "confidence": 0.8, "text_blocks": []}
        )
        engine.secondary_engine = secondary
        engine.recognize = Mock(
            return_value={
                "full_text": "組織",
                "confidence": 0.95,
                "text_blocks": [],
                "quality": {"flags": []},
            }
        )
        result = engine.recognize_consensus("img", "horizontal-ltr")
        self.assertEqual(["rapidocr", "paddleocr"], result["engines"])
        self.assertGreaterEqual(len(result["conflicts"]), 1)
        self.assertIn("engine-conflict", result["quality"]["flags"])
        self.assertLessEqual(result["confidence"], 0.7)


if __name__ == "__main__":
    unittest.main()

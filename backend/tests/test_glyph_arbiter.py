import unittest
from unittest.mock import Mock

import numpy as np

from ai_service import UNCERTAIN_MARK
from glyph_arbiter import (
    GlyphArbiter,
    approximate_char_boxes,
    majority_vote,
)


class MajorityVoteTests(unittest.TestCase):
    def test_majority_wins(self):
        result = majority_vote(["組", "組", "租"])
        self.assertEqual("組", result["glyph"])
        self.assertEqual("majority-vote", result["source"])

    def test_tie_is_uncertain(self):
        result = majority_vote(["組", "租"])
        self.assertEqual(UNCERTAIN_MARK, result["glyph"])
        self.assertEqual("vote-tie", result["source"])

    def test_empty(self):
        result = majority_vote([])
        self.assertEqual(UNCERTAIN_MARK, result["glyph"])


class GlyphArbiterTests(unittest.TestCase):
    def test_single_candidate_skips_vision(self):
        ai = Mock()
        ai.supports_vision = True
        arbiter = GlyphArbiter(ai)
        result = arbiter.arbitrate("crop.jpg", ["組織"])
        self.assertEqual("組織", result["glyph"])
        self.assertEqual("single-candidate", result["source"])
        ai._vision_json.assert_not_called()

    def test_vision_unavailable_returns_uncertain(self):
        ai = Mock()
        ai.supports_vision = False
        arbiter = GlyphArbiter(ai)
        result = arbiter.arbitrate("crop.jpg", ["組", "租"])
        self.assertEqual(UNCERTAIN_MARK, result["glyph"])
        self.assertEqual("vision-unavailable", result["source"])

    def test_candidate_constrained_arbitration(self):
        ai = Mock()
        ai.supports_vision = True
        ai._vision_json = Mock(
            return_value={"glyph": "組織", "confidence": 0.92, "reason": "糸旁可見"}
        )
        arbiter = GlyphArbiter(ai, min_confidence=0.75)
        result = arbiter.arbitrate("crop.jpg", ["組織", "租酸"])
        self.assertEqual("組織", result["glyph"])
        self.assertEqual("vlm-candidates", result["source"])
        prompt = ai._vision_json.call_args.args[1]
        self.assertIn("只根据笔画", prompt)
        self.assertIn("組織", prompt)
        self.assertIn("租酸", prompt)
        self.assertIn(UNCERTAIN_MARK, prompt)

    def test_low_confidence_becomes_uncertain(self):
        ai = Mock()
        ai.supports_vision = True
        ai._vision_json = Mock(
            return_value={"glyph": "組織", "confidence": 0.4, "reason": "模糊"}
        )
        arbiter = GlyphArbiter(ai, min_confidence=0.75)
        result = arbiter.arbitrate("crop.jpg", ["組織", "租酸"])
        self.assertEqual(UNCERTAIN_MARK, result["glyph"])

    def test_out_of_candidate_rejected(self):
        ai = Mock()
        ai.supports_vision = True
        ai._vision_json = Mock(
            return_value={"glyph": "编造字", "confidence": 0.99, "reason": "猜的"}
        )
        arbiter = GlyphArbiter(ai)
        result = arbiter.arbitrate("crop.jpg", ["組織", "租酸"])
        self.assertEqual(UNCERTAIN_MARK, result["glyph"])

    def test_approximate_char_boxes_horizontal(self):
        boxes = approximate_char_boxes(
            [[0, 0], [100, 0], [100, 20], [0, 20]],
            "今本",
            direction="horizontal-ltr",
        )
        self.assertEqual(2, len(boxes))
        self.assertEqual("今", boxes[0]["char"])
        self.assertEqual("本", boxes[1]["char"])
        self.assertEqual("approximate", boxes[0]["bbox_source"])
        # 第二字应落在右半幅
        x0 = boxes[1]["bbox"][0][0]
        self.assertGreaterEqual(x0, 49)

    def test_char_level_arbitrates_jinben_to_jintian(self):
        """低置信块「今天」中形近「天」应能兑回「本」（候选内，不编造）。"""
        ai = Mock()
        ai.supports_vision = True

        def _vision(_path, prompt, max_tokens=400):
            # 只在候选含「本」时选本；否则待辨——禁止编造
            if "本" in prompt:
                return {"glyph": "本", "confidence": 0.93, "reason": "下部非一大"}
            return {"glyph": UNCERTAIN_MARK, "confidence": 0.2, "reason": "不清"}

        ai._vision_json = Mock(side_effect=_vision)
        arbiter = GlyphArbiter(ai, min_confidence=0.75)
        # 合成一块低置信「今天」图（白底即可，VLM 已 mock）
        image = np.ones((40, 120, 3), dtype=np.uint8) * 255
        block = {
            "text": "今天",
            "confidence": 0.55,
            "bbox": [[0, 0], [120, 0], [120, 40], [0, 40]],
        }
        result = arbiter.arbitrate_low_confidence_chars(
            image, block, direction="horizontal-ltr"
        )
        self.assertEqual("今本", result["text"])
        self.assertTrue(result["decisions"])
        self.assertEqual("approximate", result["bbox_source"])
        # 候选外编造必须被拒绝：再测一次
        ai._vision_json = Mock(
            return_value={"glyph": "编造", "confidence": 0.99, "reason": "猜"}
        )
        rejected = arbiter.arbitrate_low_confidence_chars(
            image,
            {
                "text": "今天",
                "confidence": 0.4,
                "bbox": [[0, 0], [120, 0], [120, 40], [0, 40]],
            },
        )
        # 编造被拒 → 保持原字或〔待辨〕，不得变成编造
        self.assertNotIn("编造", rejected["text"])
        for item in rejected["decisions"]:
            self.assertNotEqual("编造", (item.get("arbitration") or {}).get("glyph"))


if __name__ == "__main__":
    unittest.main()

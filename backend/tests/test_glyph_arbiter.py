import unittest
from unittest.mock import Mock

import numpy as np

from ai_service import UNCERTAIN_MARK
from glyph_arbiter import (
    GlyphArbiter,
    approximate_char_boxes,
    both_engines_low_confidence,
    majority_vote,
    prepare_digram_crop,
    prepare_glyph_crop,
    _maybe_upright_glyph,
    _upscale_min_side,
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

    def test_single_candidate_consensus_engines_passthrough(self):
        """两引擎非空且一致 → 单候选可 conf=1.0。"""
        ai = Mock()
        ai.supports_vision = True
        arbiter = GlyphArbiter(ai)
        result = arbiter.arbitrate(
            "crop.jpg",
            ["務"],
            engines={"paddleocr": "務", "rapidocr": "務"},
        )
        self.assertEqual("務", result["glyph"])
        self.assertEqual(1.0, result["confidence"])
        self.assertEqual("single-candidate", result["source"])
        ai._vision_json.assert_not_called()

    def test_single_candidate_empty_engine_no_blind_pass(self):
        """空引擎 + 单候选：不得 conf=1.0 盲过；无视觉 →〔待辨〕。"""
        ai = Mock()
        ai.supports_vision = False
        arbiter = GlyphArbiter(ai)
        result = arbiter.arbitrate(
            "crop.jpg",
            ["務"],
            engines={"paddleocr": "務", "rapidocr": ""},
        )
        self.assertEqual(UNCERTAIN_MARK, result["glyph"])
        self.assertLess(result["confidence"], 1.0)
        self.assertEqual("single-candidate-empty-engine", result["source"])

    def test_single_candidate_empty_engine_falls_to_vlm(self):
        """空引擎 + 单候选 + 有视觉：走 VLM，不直通 conf=1.0。"""
        ai = Mock()
        ai.supports_vision = True
        ai._vision_json = Mock(
            return_value={
                "glyph": UNCERTAIN_MARK,
                "confidence": 0.2,
                "reason": "看不清",
            }
        )
        arbiter = GlyphArbiter(ai, min_confidence=0.75)
        result = arbiter.arbitrate(
            "crop.jpg",
            ["務"],
            engines={"paddleocr": "務", "rapidocr": ""},
        )
        self.assertEqual(UNCERTAIN_MARK, result["glyph"])
        self.assertNotEqual("single-candidate", result["source"])
        ai._vision_json.assert_called_once()

    def test_resolve_conflicts_passes_engines(self):
        ai = Mock()
        ai.supports_vision = False
        arbiter = GlyphArbiter(ai)
        resolved = arbiter.resolve_conflicts(
            "crop.jpg",
            [
                {
                    "index": 0,
                    "candidates": ["務"],
                    "engines": {"paddleocr": "務", "rapidocr": ""},
                }
            ],
        )
        self.assertEqual(1, len(resolved))
        arb = resolved[0]["arbitration"]
        self.assertEqual(UNCERTAIN_MARK, arb["glyph"])
        self.assertNotEqual(1.0, arb.get("confidence"))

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
            return_value={"glyph": "組織", "confidence": 0.4, "reason": "笔画不完整"}
        )
        arbiter = GlyphArbiter(ai, min_confidence=0.75)
        result = arbiter.arbitrate("crop.jpg", ["組織", "租酸"])
        self.assertEqual(UNCERTAIN_MARK, result["glyph"])

    def test_negation_reason_forces_uncertain_despite_high_confidence(self):
        """VLM reason 含否定词时，即使 confidence=1.0 也强制〔待辨〕。"""
        ai = Mock()
        ai.supports_vision = True
        ai._vision_json = Mock(
            return_value={
                "glyph": "組織",
                "confidence": 1.0,
                "reason": "裁切过小且模糊，无法确认笔画",
            }
        )
        arbiter = GlyphArbiter(ai, min_confidence=0.75)
        result = arbiter.arbitrate("crop.jpg", ["組織", "租酸"])
        self.assertEqual(UNCERTAIN_MARK, result["glyph"])
        self.assertIn("否定信号", result.get("reason") or "")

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
        """低置信块「今天」digram 候选应能兑回「今本」（候选内，不编造）。"""
        ai = Mock()
        ai.supports_vision = True

        def _vision(_path, prompt, max_tokens=400):
            if "今本" in prompt:
                return {"glyph": "今本", "confidence": 0.93, "reason": "下部非一大"}
            if "本" in prompt:
                return {"glyph": "本", "confidence": 0.93, "reason": "下部非一大"}
            return {"glyph": UNCERTAIN_MARK, "confidence": 0.2, "reason": "不清"}

        ai._vision_json = Mock(side_effect=_vision)
        arbiter = GlyphArbiter(ai, min_confidence=0.75)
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
        # 候选外编造必须被拒绝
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
        self.assertNotIn("编造", rejected["text"])
        for item in rejected["decisions"]:
            self.assertNotEqual("编造", (item.get("arbitration") or {}).get("glyph"))

    def test_high_confidence_jintian_forced_with_paddle_boxes(self):
        """行分 0.937 的「今天」+ 真字框：形近强制入队并兑正。"""
        ai = Mock()
        ai.supports_vision = True
        ai._vision_json = Mock(
            return_value={"glyph": "今本", "confidence": 0.91, "reason": "木字底"}
        )
        arbiter = GlyphArbiter(ai, min_confidence=0.75)
        image = np.ones((40, 80, 3), dtype=np.uint8) * 255
        block = {
            "text": "今天",
            "confidence": 0.937,
            "bbox": [[0, 0], [80, 0], [80, 40], [0, 40]],
            "chars": [
                {
                    "char": "今",
                    "index": 0,
                    "bbox_xyxy": [0, 0, 40, 40],
                    "bbox": [[0, 0], [40, 0], [40, 40], [0, 40]],
                    "line_score": 0.937,
                    "bbox_source": "paddle_word_box",
                },
                {
                    "char": "天",
                    "index": 1,
                    "bbox_xyxy": [40, 0, 80, 40],
                    "bbox": [[40, 0], [80, 0], [80, 40], [40, 40]],
                    "line_score": 0.937,
                    "bbox_source": "paddle_word_box",
                },
            ],
        }
        result = arbiter.arbitrate_low_confidence_chars(
            image, block, direction="horizontal-ltr", force_confusable=True
        )
        self.assertEqual("今本", result["text"])
        self.assertEqual("paddle_word_box", result["bbox_source"])
        self.assertTrue(result["decisions"])
        self.assertIn("confusable_digram", result["decisions"][0].get("triggers") or [])
        ai._vision_json.assert_called()

    def test_kaifang_fanggai_candidate_arbitration(self):
        """「放開」digram 候选约束仲裁兑回「開放」。"""
        ai = Mock()
        ai.supports_vision = True
        ai._vision_json = Mock(
            return_value={"glyph": "開放", "confidence": 0.88, "reason": "門字框"}
        )
        arbiter = GlyphArbiter(ai)
        image = np.ones((40, 80, 3), dtype=np.uint8) * 255
        block = {
            "text": "放開",
            "confidence": 0.95,
            "bbox": [[0, 0], [80, 0], [80, 40], [0, 40]],
            "chars": [
                {
                    "char": "放",
                    "index": 0,
                    "bbox": [[0, 0], [40, 0], [40, 40], [0, 40]],
                    "bbox_xyxy": [0, 0, 40, 40],
                    "bbox_source": "paddle_word_box",
                    "line_score": 0.95,
                },
                {
                    "char": "開",
                    "index": 1,
                    "bbox": [[40, 0], [80, 0], [80, 40], [40, 40]],
                    "bbox_xyxy": [40, 0, 80, 40],
                    "bbox_source": "paddle_word_box",
                    "line_score": 0.95,
                },
            ],
        }
        result = arbiter.arbitrate_low_confidence_chars(image, block)
        self.assertEqual("開放", result["text"])
        self.assertEqual("paddle_word_box", result["bbox_source"])

    def test_uncertain_not_backfilled_with_fluent(self):
        """VLM 低置信 →〔待辨〕，不回填通顺字。"""
        ai = Mock()
        ai.supports_vision = True
        ai._vision_json = Mock(
            return_value={"glyph": "今天", "confidence": 0.4, "reason": "不清"}
        )
        arbiter = GlyphArbiter(ai, min_confidence=0.75)
        image = np.ones((40, 80, 3), dtype=np.uint8) * 255
        block = {
            "text": "今天",
            "confidence": 0.937,
            "bbox": [[0, 0], [80, 0], [80, 40], [0, 40]],
            "chars": [
                {
                    "char": "今",
                    "index": 0,
                    "bbox": [[0, 0], [40, 0], [40, 40], [0, 40]],
                    "bbox_source": "paddle_word_box",
                    "line_score": 0.937,
                },
                {
                    "char": "天",
                    "index": 1,
                    "bbox": [[40, 0], [80, 0], [80, 40], [40, 40]],
                    "bbox_source": "paddle_word_box",
                    "line_score": 0.937,
                },
            ],
        }
        result = arbiter.arbitrate_low_confidence_chars(image, block)
        self.assertEqual(UNCERTAIN_MARK, result["text"])
        glyph = (result["decisions"][0].get("arbitration") or {}).get("glyph")
        self.assertEqual(UNCERTAIN_MARK, glyph)


class GlyphCropPrepTests(unittest.TestCase):
    def test_prepare_glyph_crop_upscales_and_uprights_portrait(self):
        # 竖长小图：模拟未旋转竖排单字
        image = np.ones((200, 100, 3), dtype=np.uint8) * 240
        image[20:180, 25:75] = 30
        crop = prepare_glyph_crop(
            image,
            [[25, 20], [75, 20], [75, 180], [25, 180]],
            min_side=224,
        )
        self.assertIsNotNone(crop)
        self.assertGreaterEqual(min(crop.shape[:2]), 224)
        # 摆正后应变扁宽（原 160h×50w → 旋转后约 50h×160w 再放大）
        self.assertGreaterEqual(crop.shape[1], crop.shape[0])

    def test_prepare_glyph_crop_180dpi_tiny_char_reaches_min_side(self):
        """模拟 180 DPI 约 43px 单字：动态 pad 后 min_side≥224。"""
        image = np.ones((80, 80, 3), dtype=np.uint8) * 245
        image[18:61, 18:61] = 20  # ~43px ink box
        crop = prepare_glyph_crop(
            image,
            [[18, 18], [61, 18], [61, 61], [18, 61]],
            min_side=224,
        )
        self.assertIsNotNone(crop)
        self.assertGreaterEqual(min(crop.shape[:2]), 224)

    def test_maybe_upright_skips_landscape(self):
        wide = np.ones((40, 80, 3), dtype=np.uint8) * 255
        out = _maybe_upright_glyph(wide)
        self.assertEqual(out.shape[:2], (40, 80))

    def test_upscale_min_side_lanczos_for_large_factor(self):
        tiny = np.ones((20, 20, 3), dtype=np.uint8) * 128
        out = _upscale_min_side(tiny, min_side=160)
        self.assertEqual(min(out.shape[:2]), 160)

    def test_prepare_digram_crop_stacks_horizontally(self):
        image = np.ones((120, 60, 3), dtype=np.uint8) * 240
        image[5:55, 10:50] = 20
        image[65:115, 10:50] = 20
        crop = prepare_digram_crop(
            image,
            [
                [[10, 5], [50, 5], [50, 55], [10, 55]],
                [[10, 65], [50, 65], [50, 115], [10, 115]],
            ],
            min_side=160,
        )
        self.assertIsNotNone(crop)
        # 两字横拼后应明显更宽
        self.assertGreater(crop.shape[1], crop.shape[0])


class ConflictCharCropArbitrationTests(unittest.TestCase):
    def test_workflow_conflict_arbitration_uses_glyph_crop(self):
        """冲突仲裁应把单字 crop（≥224）送给 VLM，而非整列。"""
        from workflow import DocumentWorkflow

        seen_shapes = []

        ai = Mock()
        ai.supports_vision = True

        def _vision(path, prompt, max_tokens=400):
            import cv2

            img = cv2.imread(str(path))
            if img is not None:
                seen_shapes.append(img.shape[:2])
            return {"glyph": "組", "confidence": 0.9, "reason": "糸旁可見"}

        ai._vision_json = Mock(side_effect=_vision)
        arbiter = GlyphArbiter(ai, min_confidence=0.75)
        # 横长列：两字
        image = np.ones((40, 80, 3), dtype=np.uint8) * 240
        image[5:35, 5:35] = 30
        image[5:35, 45:75] = 30
        wf = DocumentWorkflow.__new__(DocumentWorkflow)
        text, decisions = wf._apply_glyph_arbitration(
            image,
            "組織",
            [
                {
                    "index": 0,
                    "candidates": ["組", "租"],
                    "engines": {"paddleocr": "組", "rapidocr": "租"},
                }
            ],
            arbiter,
            primary_confidence=0.85,
            secondary_confidence=0.8,
        )
        self.assertTrue(decisions)
        self.assertTrue(seen_shapes)
        self.assertGreaterEqual(min(seen_shapes[0]), 224)
        self.assertIn("組", text)

    def test_both_engines_low_confidence_helper(self):
        self.assertTrue(both_engines_low_confidence(0.41, 0.35))
        self.assertFalse(both_engines_low_confidence(0.41, 0.7))
        self.assertFalse(both_engines_low_confidence(0.41, None))

    def test_dual_engine_low_confidence_skips_vlm(self):
        from workflow import DocumentWorkflow

        ai = Mock()
        ai.supports_vision = True
        ai._vision_json = Mock(
            return_value={"glyph": "組", "confidence": 0.99, "reason": "清晰"}
        )
        arbiter = GlyphArbiter(ai)
        image = np.ones((40, 80, 3), dtype=np.uint8) * 240
        wf = DocumentWorkflow.__new__(DocumentWorkflow)
        text, decisions = wf._apply_glyph_arbitration(
            image,
            "組織",
            [
                {
                    "index": 0,
                    "candidates": ["組", "租"],
                    "engines": {"paddleocr": "組", "rapidocr": "租"},
                }
            ],
            arbiter,
            primary_confidence=0.41,
            secondary_confidence=0.35,
        )
        ai._vision_json.assert_not_called()
        arb = decisions[0].get("arbitration") or {}
        self.assertEqual("dual-engine-low-confidence", arb.get("source"))
        self.assertEqual(UNCERTAIN_MARK, arb.get("glyph"))
        self.assertIn(UNCERTAIN_MARK, text)


class PaddleWordBoxParseTests(unittest.TestCase):
    def test_paddle_v3_blocks_attach_chars(self):
        from ocr_engine import OCREngine

        payload = {
            "rec_texts": ["今天"],
            "rec_scores": [0.937],
            "rec_polys": [[[0, 0], [80, 0], [80, 40], [0, 40]]],
            "text_word": [["今", "天"]],
            "text_word_boxes": [[[0, 0, 40, 40], [40, 0, 80, 40]]],
            "return_word_box": True,
        }
        blocks = OCREngine._paddle_v3_blocks(OCREngine.__new__(OCREngine), [payload])
        self.assertEqual(1, len(blocks))
        chars = blocks[0].get("chars") or []
        self.assertEqual(2, len(chars))
        self.assertEqual("今", chars[0]["char"])
        self.assertEqual("paddle_word_box", chars[0]["bbox_source"])
        self.assertEqual([0.0, 0.0, 40.0, 40.0], chars[0]["bbox_xyxy"])
        self.assertEqual(0.937, chars[0]["line_score"])


if __name__ == "__main__":
    unittest.main()

"""P1 FailureGate A/B 触发单测。"""

import unittest

from failure_gate import (
    collect_char_suspects,
    evaluate_region,
    evaluate_segment_failure,
)


class SegmentFailureATests(unittest.TestCase):
    def test_ink_empty_is_ocr_failed(self):
        result = evaluate_segment_failure("", has_ink=True)
        self.assertTrue(result["segment_failed"])
        self.assertTrue(result["ocr_failed"])
        self.assertTrue(any(t["signal"] == "ink_empty" for t in result["triggers"]))

    def test_no_ink_empty_not_failed(self):
        result = evaluate_segment_failure("", has_ink=False)
        self.assertFalse(result["segment_failed"])

    def test_low_han_ratio(self):
        # 20+ 字，汉字占比过低
        text = "abcdefghij" * 3  # 30 latin
        result = evaluate_segment_failure(text, has_ink=True)
        self.assertTrue(result["segment_failed"])
        self.assertTrue(any(t["signal"] == "han_ratio" for t in result["triggers"]))

    def test_fragmented_han_run(self):
        # 交错汉字+标点，平均 run 短且字数≥30
        text = "。".join("甲乙丙丁戊己庚辛壬癸") * 2  # many short runs
        result = evaluate_segment_failure(text)
        self.assertGreaterEqual(result["metrics"]["compact_len"], 30)
        self.assertTrue(
            any(t["signal"] == "avg_han_run" for t in result["triggers"])
            or result["metrics"]["avg_han_run"] >= 2.5
        )

    def test_noise_marks(self):
        text = "這是一段#有※噪声的正文内容足够长了吗再加点字"
        result = evaluate_segment_failure(text)
        self.assertTrue(any(t["signal"] == "noise_marks" for t in result["triggers"]))

    def test_line_score_fail(self):
        result = evaluate_segment_failure(
            "這是足夠長的正文用來測試行均置信度門檻是否觸發失敗",
            confidence=0.4,
            blocks=[{"text": "這是足夠長的正文", "confidence": 0.4}],
        )
        self.assertTrue(
            any(t["signal"] == "line_score_fail" for t in result["triggers"])
        )

    def test_char_ratio_only_when_coverage_complete(self):
        text = "足夠長的正文內容用於測試字符比"
        skipped = evaluate_segment_failure(
            text, char_ratio=1.9, raw_coverage_complete=False
        )
        self.assertFalse(
            any(t["signal"] == "char_ratio" for t in skipped["triggers"])
        )
        fired = evaluate_segment_failure(
            text, char_ratio=1.9, raw_coverage_complete=True
        )
        self.assertTrue(any(t["signal"] == "char_ratio" for t in fired["triggers"]))


class CharSuspectBTests(unittest.TestCase):
    def test_confusable_ignores_high_confidence(self):
        """「今天」行分 0.937 也必须进 digram 队列。"""
        blocks = [
            {
                "text": "今天創刊號",
                "confidence": 0.937,
                "chars": [
                    {
                        "char": "今",
                        "index": 0,
                        "bbox_xyxy": [0, 0, 10, 10],
                        "bbox": [[0, 0], [10, 0], [10, 10], [0, 10]],
                        "bbox_source": "paddle_word_box",
                        "line_score": 0.937,
                    },
                    {
                        "char": "天",
                        "index": 1,
                        "bbox_xyxy": [10, 0, 20, 10],
                        "bbox": [[10, 0], [20, 0], [20, 10], [10, 10]],
                        "bbox_source": "paddle_word_box",
                        "line_score": 0.937,
                    },
                ],
            }
        ]
        suspects = collect_char_suspects("今天創刊號", blocks)
        digrams = [s for s in suspects if s.get("kind") == "digram"]
        self.assertTrue(digrams)
        self.assertEqual("今天", digrams[0]["ocr_span"])
        self.assertIn("今本", digrams[0]["candidates"])
        self.assertIn("confusable_digram", digrams[0]["triggers"])
        self.assertEqual("paddle_word_box", digrams[0]["bbox_source"])

    def test_kaifang_fanggai_digram(self):
        suspects = collect_char_suspects(
            "大大放開思想",
            [{"text": "大大放開思想", "confidence": 0.99}],
        )
        digrams = [s for s in suspects if s.get("ocr_span") == "放開"]
        self.assertTrue(digrams)
        self.assertIn("開放", digrams[0]["candidates"])

    def test_engine_conflict_enqueued(self):
        conflicts = [
            {
                "index": 0,
                "char": "組",
                "candidates": ["組", "租"],
                "conflict": True,
            }
        ]
        suspects = collect_char_suspects("組織", conflicts=conflicts)
        self.assertTrue(any(s.get("kind") == "conflict" for s in suspects))

    def test_evaluate_region_combines_ab(self):
        result = evaluate_region(
            "今天創刊",
            has_ink=True,
            confidence=0.937,
            blocks=[{"text": "今天創刊", "confidence": 0.937}],
        )
        self.assertGreaterEqual(result["suspect_count"], 1)
        self.assertIn("suspects", result)


if __name__ == "__main__":
    unittest.main()

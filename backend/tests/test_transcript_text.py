"""誊录稿正文选择：完整 OCR + 低置信标注。"""

import tempfile
import unittest
from pathlib import Path

from ai_service import UNCERTAIN_MARK
from task_store import TaskStore
from transcript_text import (
    LOW_CONFIDENCE_NOTE,
    articles_to_transcript,
    choose_transcript_text,
    regions_to_ocr_transcript,
)
from workflow import DocumentWorkflow


class ArticlesToTranscriptTests(unittest.TestCase):
    def test_joins_title_subtitle_body_with_blank_line_between_articles(self):
        text = articles_to_transcript(
            [
                {
                    "title": "科學與建國",
                    "subtitle": "社論",
                    "body": "所謂進步的精神，便是科學的精神。",
                },
                {
                    "title": "讀者園地",
                    "subtitle": "",
                    "body": "歡迎大家來投稿。",
                },
            ]
        )
        self.assertEqual(
            "科學與建國\n社論\n所謂進步的精神，便是科學的精神。\n\n"
            "讀者園地\n歡迎大家來投稿。",
            text,
        )

    def test_accepts_text_alias_for_body(self):
        text = articles_to_transcript([{"title": "題", "text": "正文甲"}])
        self.assertEqual("題\n正文甲", text)

    def test_empty_articles_yield_empty_string(self):
        self.assertEqual("", articles_to_transcript([]))
        self.assertEqual("", articles_to_transcript(None))


class RegionsToOcrTranscriptTests(unittest.TestCase):
    def test_keeps_uncertain_marks_and_annotates_low_confidence(self):
        text = regions_to_ocr_transcript(
            [
                {
                    "order": 1,
                    "raw_text": f"甲{UNCERTAIN_MARK}乙",
                    "confidence": 0.9,
                },
                {
                    "order": 2,
                    "raw_text": "低置信正文一整段",
                    "confidence": 0.3,
                },
            ]
        )
        self.assertIn(f"甲{UNCERTAIN_MARK}乙", text)
        self.assertIn(LOW_CONFIDENCE_NOTE, text)
        self.assertIn("低置信正文一整段", text)
        # 标注在低置信段之前
        note_pos = text.index(LOW_CONFIDENCE_NOTE)
        body_pos = text.index("低置信正文一整段")
        self.assertLess(note_pos, body_pos)

    def test_skips_empty_regions(self):
        text = regions_to_ocr_transcript(
            [
                {"order": 1, "raw_text": "", "confidence": 0.1},
                {"order": 2, "final_region_text": "有字", "confidence": 0.9},
            ]
        )
        self.assertEqual("有字", text)
        self.assertNotIn(LOW_CONFIDENCE_NOTE, text)


class ChooseTranscriptTextTests(unittest.TestCase):
    def test_injects_missing_article_titles_into_ocr_transcript(self):
        """OCR 正文保留，同时补上聚合得到但 OCR 稿缺失的标题。"""
        page = {
            "corrected_text": "",
            "articles": [
                {
                    "title": "金華宴",
                    "body": "宴席正文",
                },
            ],
        }
        ocr_page = {
            "raw_text": "所謂進步的精神，便是科學的精神。",
            "regions": [
                {
                    "order": 1,
                    "raw_text": "所謂進步的精神，便是科學的精神。",
                    "confidence": 0.85,
                },
            ],
        }
        chosen = choose_transcript_text(page, ocr_page=ocr_page)
        self.assertIn("金華宴", chosen)
        self.assertIn("所謂進步的精神", chosen)
        self.assertLess(chosen.index("金華宴"), chosen.index("所謂進步的精神"))

    def test_keeps_uncertain_from_ocr(self):
        page = {"corrected_text": "乾净标题", "articles": []}
        ocr_page = {
            "regions": [
                {
                    "order": 1,
                    "raw_text": f"甲{UNCERTAIN_MARK}丙丁戊",
                    "confidence": 0.4,
                }
            ]
        }
        chosen = choose_transcript_text(page, ocr_page=ocr_page)
        self.assertIn(UNCERTAIN_MARK, chosen)
        self.assertIn(LOW_CONFIDENCE_NOTE, chosen)
        self.assertIn("甲", chosen)

    def test_fallback_when_no_ocr(self):
        page = {"corrected_text": "僅有保守全文", "articles": []}
        self.assertEqual("僅有保守全文", choose_transcript_text(page))

    def test_manual_edit_keeps_corrected_text(self):
        page = {
            "manually_edited": True,
            "corrected_text": "人工定稿",
            "articles": [{"title": "題", "body": "模型正文很长很长很长"}],
        }
        ocr_page = {
            "regions": [{"order": 1, "raw_text": "OCR原文", "confidence": 0.9}]
        }
        self.assertEqual("人工定稿", choose_transcript_text(page, ocr_page=ocr_page))

    def test_articles_only_as_last_resort(self):
        page = {
            "corrected_text": "",
            "articles": [{"title": "題", "body": "兜底正文"}],
        }
        self.assertEqual("題\n兜底正文", choose_transcript_text(page))

    def test_page6_style_ocr_body_not_titles_only(self):
        """复现第6页：corrected 仅标题时，OCR regions 仍输出完整正文。"""
        page = {
            "corrected_text": (
                f"{UNCERTAIN_MARK}6{UNCERTAIN_MARK}\n科學與建國\n"
                f"於{UNCERTAIN_MARK}北客舍\n北京人化石被日人掘去\n讀者園地"
            ),
            "articles": [
                {
                    "title": "科學與建國",
                    "body": "所謂進步的精神，便是科學的精神。" * 10,
                },
            ],
        }
        ocr_page = {
            "regions": [
                {
                    "order": 1,
                    "raw_text": "科學與建國",
                    "confidence": 0.9,
                },
                {
                    "order": 2,
                    "raw_text": "所謂進步的精神，便是科學的精神。" * 10,
                    "confidence": 0.8,
                },
                {
                    "order": 3,
                    "raw_text": "平電世界聞名之北京人化石已失蹤。" * 5,
                    "confidence": 0.75,
                },
                {
                    "order": 4,
                    "raw_text": "我們這個週刊，決不是幾個人的刊物。" * 8,
                    "confidence": 0.7,
                },
            ]
        }
        chosen = choose_transcript_text(page, ocr_page=ocr_page)
        self.assertIn("所謂進步的精神", chosen)
        self.assertIn("北京人化石已失蹤", chosen)
        self.assertIn("決不是幾個人的刊物", chosen)

    def test_rejects_inflated_aggregate_text(self):
        """聚合稿虚增超过 1.5x 时回退 OCR，不采用扩写正文。"""
        inflated = "臆造补写整句内容" * 40  # 远超 1.5x，且无〔待辨〕
        page = {
            "corrected_text": inflated,
            "articles": [{"title": "題", "body": inflated}],
        }
        ocr_page = {
            "regions": [
                {
                    "order": 1,
                    "raw_text": f"甲{UNCERTAIN_MARK}丙丁戊己庚辛" * 10,
                    "confidence": 0.8,
                }
            ]
        }
        chosen = choose_transcript_text(page, ocr_page=ocr_page)
        self.assertIn(UNCERTAIN_MARK, chosen)
        self.assertNotIn("臆造补写", chosen)
        self.assertIn("甲", chosen)


class SaveCorrectedUsesOcrTests(unittest.TestCase):
    def test_corrected_txt_uses_ocr_regions_not_articles_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = TaskStore(Path(tmp))
            task = store.create("demo.pdf", {"dpi": 72, "max_pages": 1})
            tid = task["id"]
            workflow = DocumentWorkflow(store, ocr=None, ai=None)
            raw = {
                "pages": [
                    {
                        "page_number": 1,
                        "raw_text": "標題\n完整OCR正文",
                        "regions": [
                            {
                                "order": 1,
                                "raw_text": "標題",
                                "confidence": 0.9,
                            },
                            {
                                "order": 2,
                                "raw_text": "完整OCR正文",
                                "confidence": 0.35,
                            },
                        ],
                    },
                ]
            }
            pages = [
                {
                    "page_number": 1,
                    "corrected_text": "僅標題",
                    "articles": [
                        {"title": "科學與建國", "body": "AI补录正文不应优先。"},
                    ],
                }
            ]
            saved = workflow._save_corrected_result(tid, pages, raw)
            self.assertIn("完整OCR正文", saved["full_text"])
            self.assertIn(LOW_CONFIDENCE_NOTE, saved["full_text"])
            self.assertNotIn("AI补录正文不应优先", saved["full_text"])
            txt = (store.task_dir(tid) / "corrected.txt").read_text(encoding="utf-8")
            self.assertIn("完整OCR正文", txt)
            self.assertIn("標題", txt)


if __name__ == "__main__":
    unittest.main()

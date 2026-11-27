"""誊录稿正文选择：articles 优先 + 乱码兜底。"""

import tempfile
import unittest
from pathlib import Path

from ai_service import UNCERTAIN_MARK
from task_store import TaskStore
from transcript_text import (
    articles_to_transcript,
    choose_transcript_text,
    transcript_quality_flags,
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


class ChooseTranscriptTextTests(unittest.TestCase):
    def test_prefers_articles_over_short_corrected_text(self):
        page = {
            "corrected_text": "科學與建國\n讀者園地",
            "articles": [
                {
                    "title": "科學與建國",
                    "body": "所謂進步的精神，便是科學的精神。" * 3,
                },
                {"title": "讀者園地", "body": "歡迎大家來投稿。" * 3},
            ],
        }
        chosen = choose_transcript_text(page)
        self.assertIn("所謂進步的精神", chosen)
        self.assertIn("歡迎大家來投稿", chosen)
        self.assertGreater(len(chosen), len(page["corrected_text"]))

    def test_fallback_when_no_articles(self):
        page = {"corrected_text": "僅有保守全文", "articles": []}
        self.assertEqual("僅有保守全文", choose_transcript_text(page))

    def test_manual_edit_keeps_corrected_text(self):
        page = {
            "manually_edited": True,
            "corrected_text": "人工定稿",
            "articles": [{"title": "題", "body": "模型正文很长很长很长"}],
        }
        self.assertEqual("人工定稿", choose_transcript_text(page))

    def test_fallback_when_uncertain_ratio_too_high(self):
        mark = UNCERTAIN_MARK
        # 4 个待辨 + 2 个实字 → 待辨单元占比 4/6 > 30%
        joined_body = f"{mark}{mark}甲{mark}{mark}乙"
        page = {
            "corrected_text": "可靠的保守誊录正文内容足够长",
            "articles": [{"title": "題", "body": joined_body}],
        }
        flags = transcript_quality_flags(
            articles_to_transcript(page["articles"]), page["corrected_text"]
        )
        self.assertTrue(any(f.startswith("uncertain_ratio=") for f in flags))
        self.assertEqual(page["corrected_text"], choose_transcript_text(page))

    def test_fallback_when_articles_much_shorter(self):
        page = {
            "corrected_text": "这是一段相当完整的保守誊录正文，包含足够多的汉字用于长度比较。",
            "articles": [{"title": "短", "body": "短"}],
        }
        flags = transcript_quality_flags(
            articles_to_transcript(page["articles"]), page["corrected_text"]
        )
        self.assertTrue(any(f.startswith("shorter_than_corrected=") for f in flags))
        self.assertEqual(page["corrected_text"], choose_transcript_text(page))

    def test_fallback_when_abnormal_kana_heavy(self):
        # 假名占比过高 → 乱码信号
        page = {
            "corrected_text": "這是正常的中文保守誊录正文一段。",
            "articles": [
                {
                    "title": "亂",
                    "body": "ノへT向アカサタナハマヤラワ證辨ノへアカサ",
                }
            ],
        }
        flags = transcript_quality_flags(
            articles_to_transcript(page["articles"]), page["corrected_text"]
        )
        self.assertTrue(any(f.startswith("abnormal_chars=") for f in flags))
        self.assertEqual(page["corrected_text"], choose_transcript_text(page))

    def test_page6_style_three_articles_not_titles_only(self):
        """复现第6页：corrected_text 仅标题，articles 有三篇正文。"""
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
                {
                    "title": "北京人化石被日人掘去",
                    "body": "平電世界聞名之北京人化石已失蹤。" * 5,
                },
                {
                    "title": "讀者園地",
                    "body": "我們這個週刊，決不是幾個人的刊物。" * 8,
                },
            ],
        }
        chosen = choose_transcript_text(page)
        self.assertIn("所謂進步的精神", chosen)
        self.assertIn("北京人化石已失蹤", chosen)
        self.assertIn("決不是幾個人的刊物", chosen)


class SaveCorrectedUsesArticlesTests(unittest.TestCase):
    def test_corrected_txt_uses_articles_body(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = TaskStore(Path(tmp))
            task = store.create("demo.pdf", {"dpi": 72, "max_pages": 1})
            tid = task["id"]
            workflow = DocumentWorkflow(store, ocr=None, ai=None)
            raw = {
                "pages": [
                    {"page_number": 1, "raw_text": "raw"},
                ]
            }
            pages = [
                {
                    "page_number": 1,
                    "corrected_text": "僅標題",
                    "articles": [
                        {"title": "科學與建國", "body": "完整正文內容在此。"},
                    ],
                }
            ]
            saved = workflow._save_corrected_result(tid, pages, raw)
            self.assertIn("完整正文內容在此", saved["full_text"])
            txt = (store.task_dir(tid) / "corrected.txt").read_text(encoding="utf-8")
            self.assertIn("完整正文內容在此", txt)
            self.assertIn("科學與建國", txt)


if __name__ == "__main__":
    unittest.main()

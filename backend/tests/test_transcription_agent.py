import unittest
from unittest.mock import Mock

from ai_service import UNCERTAIN_MARK
from transcription_agent import TranscriptionAgent


class TranscriptionAgentTests(unittest.TestCase):
    def test_accepts_clean_aggregation_in_one_round(self):
        agent = TranscriptionAgent(ai=None, max_rounds=3)
        regions = [
            {
                "region_id": "r0",
                "label": "title",
                "raw_text": "發刊辭",
                "confidence": 0.9,
            },
            {
                "region_id": "r1",
                "label": "body",
                "raw_text": "今本創刊號出版，幾十年來思想開放。",
                "confidence": 0.9,
            },
        ]

        def aggregate_once(_regions):
            return {
                "articles": [
                    {
                        "id": "a1",
                        "title": "發刊辭",
                        "subtitle": "",
                        "body": "今本創刊號出版，幾十年來思想開放。",
                    }
                ],
                "corrected_text": "發刊辭\n今本創刊號出版，幾十年來思想開放。",
                "warnings": [],
            }

        coverage = {
            "regions": [
                {
                    "index_id": "P01-B01",
                    "region_id": "r1",
                    "status": "completed",
                    "lines": [],
                }
            ],
            "check": {
                "ok": True,
                "total_regions": 1,
                "completed_regions": 1,
                "missing_regions": 0,
                "pending_regions": 0,
                "warnings": [],
            },
        }
        result = agent.run(
            page_number=1,
            regions=regions,
            aggregate_once=aggregate_once,
            coverage=coverage,
        )
        self.assertEqual(1, len(result["agent_audit"]))
        self.assertTrue(result["agent_audit"][0]["ok"])
        self.assertIn("collation_report", result)
        self.assertEqual("collation-report-v1", result["collation_report"]["schema"])
        self.assertIn("今本", result["corrected_text"])

    def test_detects_semantic_rewrite_and_refurnaces(self):
        agent = TranscriptionAgent(ai=None, max_rounds=2)
        regions = [
            {
                "region_id": "r1",
                "raw_text": "今本創刊號出版",
                "confidence": 0.9,
                "ocr_conflicts": [],
            }
        ]
        calls = {"n": 0}

        def aggregate_once(_regions):
            calls["n"] += 1
            if calls["n"] == 1:
                return {
                    "articles": [
                        {
                            "id": "a1",
                            "title": "x",
                            "subtitle": "",
                            "body": "今天創刊號出版",
                        }
                    ],
                    "corrected_text": "今天創刊號出版",
                    "warnings": [],
                }
            return {
                "articles": [
                    {
                        "id": "a1",
                        "title": "x",
                        "subtitle": "",
                        "body": "今本創刊號出版",
                    }
                ],
                "corrected_text": "今本創刊號出版",
                "warnings": [],
            }

        coverage = {
            "check": {
                "ok": True,
                "missing_regions": 0,
                "pending_regions": 0,
                "warnings": [],
            }
        }
        result = agent.run(
            page_number=1,
            regions=regions,
            aggregate_once=aggregate_once,
            coverage=coverage,
        )
        self.assertGreaterEqual(calls["n"], 2)
        self.assertFalse(result["agent_audit"][0]["ok"])
        self.assertTrue(
            any("语义替换" in issue for issue in result["agent_audit"][0]["issues"])
        )
        self.assertIn("今本", result["corrected_text"])

    def test_self_check_flags_inflation(self):
        agent = TranscriptionAgent(ai=None)
        issues = agent.self_check(
            {
                "corrected_text": "一二三四五六七八九十" * 5,
                "articles": [{"id": "a1", "title": "t", "body": "b"}],
            },
            [{"raw_text": "一二三"}],
            coverage={
                "check": {
                    "ok": True,
                    "missing_regions": 0,
                    "pending_regions": 0,
                    "empty_regions": 0,
                },
                "regions": [
                    {
                        "region_id": "r1",
                        "status": "completed",
                        "label": "body",
                    }
                ],
            },
        )
        self.assertTrue(any("虚增" in i for i in issues))

    def test_self_check_flags_inflation_even_when_coverage_incomplete(self):
        """coverage 不完整也不再门控：3x 虚增必须拦下。"""
        agent = TranscriptionAgent(ai=None)
        # 模拟实测回归：OCR 464 → 正文 1557（约 3.36x）
        raw_short = "甲" * 464
        transcript_long = "乙" * 1557
        issues = agent.self_check(
            {
                "corrected_text": transcript_long,
                "articles": [{"id": "a1", "title": "t", "body": transcript_long}],
            },
            [
                {"region_id": "r1", "raw_text": raw_short, "label": "body"},
                {"region_id": "r13", "raw_text": "", "label": "metadata"},
            ],
            coverage={
                "check": {
                    "ok": True,  # empty 不破坏 ok，但覆盖并不完整
                    "missing_regions": 0,
                    "pending_regions": 0,
                    "empty_regions": 1,
                },
                "regions": [
                    {
                        "region_id": "r1",
                        "status": "completed",
                        "label": "body",
                    },
                    {
                        "region_id": "r13",
                        "status": "empty",
                        "label": "metadata",
                    },
                ],
            },
        )
        self.assertTrue(any("虚增" in i for i in issues))
        ratio = len(transcript_long) / len(raw_short)
        self.assertGreater(ratio, 1.12)

    def test_self_check_allows_mild_fill_under_inflation_threshold(self):
        """稀疏单字替换：长度不变且可对齐，不报虚增/编造。"""
        agent = TranscriptionAgent(ai=None)
        raw = "甲" * 100
        chars = list(raw)
        for idx in (10, 30, 50, 70, 90):
            chars[idx] = "乙"
        mild = "".join(chars)
        issues = agent.self_check(
            {
                "corrected_text": mild,
                "articles": [{"id": "a1", "title": "t", "body": mild}],
            },
            [{"region_id": "r1", "raw_text": raw, "label": "body"}],
            coverage=None,
        )
        self.assertFalse(any("虚增" in i for i in issues))
        self.assertFalse(any("编造" in i for i in issues))

    def test_self_check_flags_hallucinated_modern_content(self):
        agent = TranscriptionAgent(ai=None)
        raw = "返鄉運動會之墾殖班昨日成立並開始訓練"
        hallucinated = raw + "江泽民张国焘邓颖超"
        issues = agent.self_check(
            {
                "corrected_text": hallucinated,
                "articles": [{"id": "a1", "title": "t", "body": hallucinated}],
            },
            [{"region_id": "r1", "raw_text": raw, "label": "body"}],
            coverage=None,
        )
        self.assertTrue(any("编造" in i or "虚增" in i for i in issues))

    def test_inflation_refurnace_passes_aggregate_hint(self):
        """虚增回炉下一轮聚合须带 INFLATION_REFURNACE_HINT。"""
        from transcription_agent import INFLATION_REFURNACE_HINT

        calls = []

        def aggregate_once(regions, aggregate_hint=""):
            calls.append(aggregate_hint)
            # 第一轮虚增，第二轮收敛
            if len(calls) == 1:
                return {
                    "corrected_text": "扩" * 200,
                    "articles": [{"id": "a1", "title": "题", "body": "扩" * 200}],
                    "warnings": [],
                }
            return {
                "corrected_text": "原" * 100,
                "articles": [{"id": "a1", "title": "题", "body": "原" * 100}],
                "warnings": [],
            }

        agent = TranscriptionAgent(ai=None, max_rounds=3)
        agent.run(
            page_number=1,
            regions=[{"region_id": "r1", "raw_text": "原" * 100}],
            aggregate_once=aggregate_once,
            coverage=None,
        )
        self.assertGreaterEqual(len(calls), 2)
        self.assertEqual("", calls[0])
        self.assertIn(INFLATION_REFURNACE_HINT, calls[1])

    def test_collation_report_lists_uncertain_mark(self):
        agent = TranscriptionAgent(ai=None, max_rounds=1)
        regions = [
            {
                "region_id": "r1",
                "raw_text": f"字{UNCERTAIN_MARK}詞",
                "confidence": 0.5,
                "glyph_arbitrations": [
                    {
                        "index": 1,
                        "conflict": True,
                        "arbitration": {
                            "glyph": UNCERTAIN_MARK,
                            "reason": "看不清",
                        },
                    }
                ],
            }
        ]

        def aggregate_once(_regions):
            return {
                "articles": [
                    {
                        "id": "a1",
                        "title": "t",
                        "subtitle": "",
                        "body": f"字{UNCERTAIN_MARK}詞",
                    }
                ],
                "corrected_text": f"字{UNCERTAIN_MARK}詞",
                "warnings": [],
            }

        result = agent.run(
            page_number=3,
            regions=regions,
            aggregate_once=aggregate_once,
            coverage={
                "check": {
                    "ok": True,
                    "missing_regions": 0,
                    "pending_regions": 0,
                    "warnings": [],
                }
            },
        )
        uncertain = result["collation_report"]["uncertain_glyphs"]
        self.assertTrue(uncertain)
        self.assertTrue(any(u.get("glyph") == UNCERTAIN_MARK for u in uncertain))


class CollationReportWriteTests(unittest.TestCase):
    def test_write_json_and_markdown(self):
        import tempfile
        from pathlib import Path

        from collation_report import build_collation_report, write_collation_report

        report = build_collation_report(
            page_number=1,
            regions=[{"region_id": "r1", "raw_text": "甲", "label": "body"}],
            aggregated={
                "corrected_text": "甲",
                "articles": [{"id": "a1", "title": "題", "body": "甲"}],
                "warnings": [],
            },
            coverage={
                "regions": [
                    {
                        "index_id": "P01-B01",
                        "region_id": "r1",
                        "status": "completed",
                        "lines": [],
                    }
                ],
                "check": {
                    "ok": True,
                    "total_regions": 1,
                    "completed_regions": 1,
                    "missing_regions": 0,
                    "pending_regions": 0,
                    "warnings": [],
                },
            },
            document_meta={"filename": "demo.pdf"},
        )
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_collation_report(Path(tmp), report, also_markdown=True)
            self.assertTrue((Path(tmp) / paths["json"]).exists())
            self.assertTrue((Path(tmp) / paths["markdown"]).exists())
            md = (Path(tmp) / paths["markdown"]).read_text(encoding="utf-8")
            self.assertIn("校勘与完整性报告", md)
            self.assertIn("demo.pdf", md)

    def test_extract_masthead_fills_title_and_date(self):
        from collation_report import extract_document_meta

        regions = [
            {
                "region_id": "r0",
                "order": 1,
                "label": "masthead",
                "raw_text": "現代週刊 民國三十三年十二月三十一日 第一版",
            },
            {
                "region_id": "r1",
                "order": 2,
                "label": "body",
                "raw_text": "正文……",
            },
        ]
        meta = extract_document_meta(regions, ai=None)
        self.assertEqual("現代週刊", meta["title"])
        self.assertIn("民國三十三年", meta["date"])
        self.assertNotEqual("〔待辨〕", meta["date"])

    def test_extract_masthead_empty_stays_uncertain(self):
        from collation_report import extract_document_meta

        meta = extract_document_meta(
            [
                {
                    "region_id": "r0",
                    "order": 1,
                    "label": "masthead",
                    "raw_text": "",
                }
            ],
            ai=None,
        )
        self.assertEqual("〔待辨〕", meta["title"])
        self.assertEqual("〔待辨〕", meta["date"])
        self.assertEqual("〔待辨〕", meta["edition"])

    def test_extract_prefers_transcript_over_fragmented_raw(self):
        """竖排报头 OCR 乱序时，应从誊录稿开头抽出刊名/日期。"""
        from collation_report import extract_document_meta

        regions = [
            {
                "region_id": "r0",
                "order": 1,
                "label": "masthead",
                # RapidOCR 对大字竖排的碎片乱序，无法直接读出刊名/日期
                "raw_text": "刊發上州現周",
            },
            {
                "region_id": "r1",
                "order": 2,
                "label": "body",
                "raw_text": "正文……",
            },
        ]
        transcribed = (
            "現代週刊\n創刊號\n發刊辭\n民國三十四年十二月十日發行\n"
            "今本創刊號出版，幾十年來思想開放。"
        )
        meta = extract_document_meta(
            regions, ai=None, transcribed_text=transcribed
        )
        self.assertEqual("現代週刊", meta["title"])
        self.assertIn("民國三十四年", meta["date"])
        self.assertIn("十二月十日", meta["date"])
        self.assertEqual("transcript", meta.get("masthead_source"))

    def test_extract_empty_transcript_stays_uncertain_on_fragmented_raw(self):
        """空誊录稿 + 碎片 raw：不得编造，保持〔待辨〕。"""
        from collation_report import extract_document_meta

        meta = extract_document_meta(
            [
                {
                    "region_id": "r0",
                    "order": 1,
                    "label": "masthead",
                    "raw_text": "刊發上州現周",
                }
            ],
            ai=None,
            transcribed_text="",
        )
        self.assertEqual("〔待辨〕", meta["title"])
        self.assertEqual("〔待辨〕", meta["date"])
        self.assertEqual("〔待辨〕", meta["edition"])

    def test_agent_report_uses_masthead_meta(self):
        agent = TranscriptionAgent(ai=None, max_rounds=1)
        regions = [
            {
                "region_id": "r0",
                "order": 1,
                "label": "masthead",
                "raw_text": "大公報 民國三十四年一月一日",
                "confidence": 0.9,
            },
            {
                "region_id": "r1",
                "order": 2,
                "label": "body",
                "raw_text": "今本創刊號出版",
                "confidence": 0.9,
            },
        ]

        def aggregate_once(_regions):
            return {
                "articles": [
                    {
                        "id": "a1",
                        "title": "發刊",
                        "subtitle": "",
                        "body": "今本創刊號出版",
                    }
                ],
                "corrected_text": "今本創刊號出版",
                "warnings": [],
            }

        result = agent.run(
            page_number=1,
            regions=regions,
            aggregate_once=aggregate_once,
            coverage={
                "check": {
                    "ok": True,
                    "missing_regions": 0,
                    "pending_regions": 0,
                    "empty_regions": 0,
                    "warnings": [],
                },
                "regions": [
                    {"region_id": "r0", "status": "completed"},
                    {"region_id": "r1", "status": "completed"},
                ],
            },
            task={"filename": "1945.pdf"},
        )
        doc = result["collation_report"]["document"]
        self.assertEqual("大公報", doc["title"])
        self.assertIn("民國三十四年", doc["date"])

    def test_self_check_flags_ocr_failed_regions(self):
        agent = TranscriptionAgent(ai=None)
        issues = agent.self_check(
            {"corrected_text": "標題", "articles": [{"id": "a1", "body": "標題"}]},
            [{"region_id": "r1", "raw_text": "", "ocr_failed": True}],
            {
                "check": {
                    "ok": False,
                    "missing_regions": 0,
                    "pending_regions": 0,
                    "ocr_failed_regions": 2,
                    "warnings": ["覆盖可疑"],
                }
            },
        )
        self.assertTrue(any("OCR失败" in i for i in issues))

    def test_reocr_callback_ignored_keeps_ocr_text(self):
        """视觉补录已停用：即使传入 reocr_region 也不改写 OCR 原文。"""
        agent = TranscriptionAgent(ai=None, max_rounds=1)
        regions = [
            {
                "region_id": "r1",
                "raw_text": "〔待辨〕" * 12,
                "final_region_text": "〔待辨〕" * 12,
                "confidence": 0.2,
                "ocr_failed": True,
                "has_ink": True,
            }
        ]
        seen = {"called": False}

        def reocr_region(region):
            seen["called"] = True
            return {**region, "raw_text": "不應出現的補錄"}

        def aggregate_once(regs):
            self.assertEqual("〔待辨〕" * 12, regs[0]["raw_text"])
            return {
                "articles": [{"id": "a1", "title": "", "body": regs[0]["raw_text"]}],
                "corrected_text": regs[0]["raw_text"],
                "warnings": [],
            }

        result = agent.run(
            page_number=1,
            regions=regions,
            aggregate_once=aggregate_once,
            reocr_region=reocr_region,
        )
        self.assertFalse(seen["called"])
        self.assertIn("〔待辨〕", result["corrected_text"])
        self.assertNotIn("不應出現的補錄", result["corrected_text"])


if __name__ == "__main__":
    unittest.main()

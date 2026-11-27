import unittest
from unittest.mock import Mock

from ai_service import UNCERTAIN_MARK
from transcription_agent import TranscriptionAgent, region_needs_vision_reocr


class TranscriptionAgentTests(unittest.TestCase):
    def test_accepts_clean_aggregation_in_one_round(self):
        agent = TranscriptionAgent(ai=None, max_rounds=3)
        regions = [
            {
                "region_id": "r1",
                "raw_text": "今本創刊號出版，幾十年來思想開放。",
                "confidence": 0.9,
            }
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

    def test_self_check_skips_inflation_when_raw_coverage_incomplete(self):
        """raw 短、誊录长，但 coverage 有 empty/缺失 → 视为忠实补全，不报虚增。"""
        agent = TranscriptionAgent(ai=None)
        # 模拟实测：columnwise ~1100 字，LLM 补全 ~2000 字，比约 1.9
        raw_short = "甲" * 1100
        transcript_long = "乙" * 2100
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
        self.assertFalse(any("虚增" in i for i in issues))
        ratio = len(transcript_long) / len(raw_short)
        self.assertGreater(ratio, 1.35)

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

    def test_region_needs_vision_reocr_for_ocr_failed(self):
        self.assertTrue(
            region_needs_vision_reocr(
                {"ocr_failed": True, "raw_text": "", "confidence": 0.0}
            )
        )
        self.assertTrue(
            region_needs_vision_reocr(
                {"has_ink": True, "raw_text": "", "confidence": 0.9}
            )
        )
        self.assertTrue(
            region_needs_vision_reocr(
                {
                    "has_ink": True,
                    "raw_text": "殘",
                    "confidence": 0.2,
                }
            )
        )
        self.assertFalse(
            region_needs_vision_reocr(
                {
                    "ocr_failed": False,
                    "has_ink": True,
                    "raw_text": "正常正文",
                    "confidence": 0.9,
                }
            )
        )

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

    def test_pre_reocr_fills_ocr_failed_before_aggregate(self):
        """有墨无字区域应在首轮聚合前被视觉补录回填。"""
        agent = TranscriptionAgent(ai=None, max_rounds=1)
        regions = [
            {
                "region_id": "r1",
                "raw_text": "",
                "final_region_text": "",
                "confidence": 0.0,
                "ocr_failed": True,
                "has_ink": True,
            },
            {
                "region_id": "r2",
                "raw_text": "已有正文",
                "confidence": 0.9,
            },
        ]
        seen = {"texts": []}

        def reocr_region(region):
            self.assertEqual("r1", region["region_id"])
            return {
                **region,
                "raw_text": "視覺補錄正文一段",
                "final_region_text": "視覺補錄正文一段",
                "confidence": 0.8,
            }

        def aggregate_once(regs):
            seen["texts"] = [
                str(r.get("raw_text") or "") for r in regs if r.get("region_id") == "r1"
            ]
            return {
                "articles": [
                    {
                        "id": "a1",
                        "title": "t",
                        "subtitle": "",
                        "body": "視覺補錄正文一段\n已有正文",
                    }
                ],
                "corrected_text": "視覺補錄正文一段\n已有正文",
                "warnings": [],
            }

        result = agent.run(
            page_number=1,
            regions=regions,
            aggregate_once=aggregate_once,
            reocr_region=reocr_region,
            coverage={
                "check": {
                    "ok": True,
                    "missing_regions": 0,
                    "pending_regions": 0,
                    "ocr_failed_regions": 0,
                    "warnings": [],
                }
            },
        )
        self.assertEqual(["視覺補錄正文一段"], seen["texts"])
        self.assertIn("視覺補錄正文一段", result["corrected_text"])

    def test_refurnace_reocr_on_ocr_failed_issue(self):
        agent = TranscriptionAgent(ai=None)
        regions = [
            {
                "region_id": "r10",
                "raw_text": "",
                "confidence": 0.0,
                "ocr_failed": True,
                "has_ink": True,
                "ocr_conflicts": [],
            }
        ]

        def reocr_region(region):
            return {
                **region,
                "raw_text": "補上的字",
                "final_region_text": "補上的字",
            }

        updated = agent.refurnace(
            regions,
            ["OCR失败 1 个区域（有墨无字）"],
            reocr_region=reocr_region,
        )
        self.assertEqual("補上的字", updated[0]["raw_text"])
        self.assertFalse(updated[0].get("ocr_failed"))
        self.assertTrue(updated[0].get("_refurnaced"))


if __name__ == "__main__":
    unittest.main()

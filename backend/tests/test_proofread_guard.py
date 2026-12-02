"""确定性拼接与防幻觉对齐校验。"""

import unittest

from proofread_guard import (
    UNCERTAIN_MARK,
    apply_proofread_or_fallback,
    assemble_articles_from_units,
    find_hallucinated_spans,
    merge_proofread_into_base,
    proofread_passes_guard,
    resolve_unit_title,
)


class ProofreadGuardTests(unittest.TestCase):
    def test_assemble_uses_ocr_text_only(self):
        units = [
            {
                "unit_id": "u1",
                "kind": "article",
                "bound": True,
                "direction": "vertical-rtl",
                "title_text": "北平",
                "title_hint": "",
                "subtitle_text": "",
                "body_text": "南京失守後臨時政府",
                "extra_text": "",
                "ordered_text": "北平\n南京失守後臨時政府",
            }
        ]
        result = assemble_articles_from_units(units)
        self.assertEqual("北平", result["articles"][0]["title"])
        self.assertEqual("南京失守後臨時政府", result["articles"][0]["body"])
        self.assertIn("北平", result["corrected_text"])
        self.assertIn("南京失守", result["corrected_text"])

    def test_title_falls_back_to_hint_not_invention(self):
        unit = {
            "title_text": "",
            "title_hint": "標題：老申報",
        }
        self.assertEqual("老申報", resolve_unit_title(unit))

    def test_single_char_fix_passes_guard(self):
        source = "齊爕元將軍來京"
        candidate = "齊燮元將軍來京"
        ok, reason = proofread_passes_guard(source, candidate)
        self.assertTrue(ok, reason)
        out, used, _ = apply_proofread_or_fallback(source, candidate)
        self.assertTrue(used)
        self.assertEqual(candidate, out)

    def test_uncertain_fill_passes_guard(self):
        source = f"今本{UNCERTAIN_MARK}刊號"
        candidate = "今本創刊號"
        ok, reason = proofread_passes_guard(source, candidate)
        self.assertTrue(ok, reason)

    def test_hallucination_rejected(self):
        source = "返鄉運動會之墾殖班昨日成立"
        candidate = (
            "二千六百九十六年，中國國民黨第三次全國代表大會"
            "江泽民张国焘邓颖超黄洋界上炮声隆"
        )
        ok, reason = proofread_passes_guard(source, candidate)
        self.assertFalse(ok)
        self.assertTrue(reason)
        spans = find_hallucinated_spans(candidate, source)
        self.assertTrue(spans)
        out, used, _ = apply_proofread_or_fallback(source, candidate)
        self.assertFalse(used)
        self.assertEqual(source, out)

    def test_dedupe_duplicate_titles(self):
        units = [
            {
                "unit_id": "u1",
                "kind": "article",
                "bound": True,
                "direction": "vertical-rtl",
                "title_text": "小旅館",
                "body_text": "短",
                "subtitle_text": "",
                "extra_text": "",
            },
            {
                "unit_id": "u2",
                "kind": "article",
                "bound": True,
                "direction": "vertical-rtl",
                "title_text": "小旅館",
                "body_text": "這是更長的正文內容應保留標題",
                "subtitle_text": "",
                "extra_text": "",
            },
        ]
        result = assemble_articles_from_units(units)
        titled = [a for a in result["articles"] if a.get("title") == "小旅館"]
        self.assertEqual(1, len(titled))
        self.assertIn("更長", titled[0]["body"])
        self.assertTrue(any("重复标题" in w for w in result["warnings"]))

    def test_assemble_demotes_empty_titled_article(self):
        units = [
            {
                "unit_id": "u1",
                "kind": "article",
                "bound": False,
                "direction": "vertical-rtl",
                "title_text": "徽州四通八達",
                "subtitle_text": "",
                "body_text": "",
                "extra_text": "",
            },
            {
                "unit_id": "u2",
                "kind": "article",
                "bound": True,
                "direction": "vertical-rtl",
                "title_text": "北平",
                "subtitle_text": "",
                "body_text": "南京失守後臨時政府",
                "extra_text": "",
            },
        ]
        result = assemble_articles_from_units(units)
        titled = [a for a in result["articles"] if a.get("title")]
        self.assertEqual(1, len(titled))
        self.assertEqual("北平", titled[0]["title"])
        self.assertFalse(
            any(
                a.get("title") == "徽州四通八達"
                for a in result["articles"]
            )
        )

    def test_merge_falls_back_hallucinated_body(self):
        base = {
            "articles": [
                {
                    "id": "u1",
                    "title": "請命書",
                    "subtitle": "",
                    "body": "災難中之同胞亟待救助",
                    "direction": "vertical-rtl",
                }
            ],
            "corrected_text": "請命書\n災難中之同胞亟待救助",
            "warnings": [],
        }
        proofread = {
            "articles": [
                {
                    "id": "u1",
                    "title": "請命書",
                    "subtitle": "",
                    "body": "江泽民在大會上發表重要講話黄洋界上炮声隆",
                }
            ],
            "corrected_text": "請命書\n江泽民在大會上發表重要講話黄洋界上炮声隆",
            "corrections": [],
            "warnings": [],
        }
        merged = merge_proofread_into_base(base, proofread)
        self.assertEqual("災難中之同胞亟待救助", merged["articles"][0]["body"])
        self.assertNotIn("江泽民", merged["corrected_text"])
        self.assertTrue(
            any("回退" in w or "对齐" in w for w in merged.get("warnings") or [])
        )


if __name__ == "__main__":
    unittest.main()

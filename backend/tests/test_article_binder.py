import unittest

from article_binder import bind_article_units, units_for_prompt


class ArticleBinderTests(unittest.TestCase):
    def test_spatial_preferred_over_wrong_article_id(self):
        """错误 article_id 分组时，仍按空间把正文绑到紧邻标题。"""
        regions = [
            {
                "region_id": "t_peiping",
                "label": "title",
                "article_id": "a-wrong-shared",
                "order": 1,
                "bbox": {"x": 0.88, "y": 0.08, "width": 0.04, "height": 0.28},
                "raw_text": "北平新組織成立說",
            },
            {
                "region_id": "b_peiping",
                "label": "body",
                # 故意标成请命书的 id，模拟视觉分组错误
                "article_id": "a-wrong-shared",
                "order": 2,
                "bbox": {"x": 0.82, "y": 0.09, "width": 0.05, "height": 0.45},
                "raw_text": "南京失守以後世人早已知北平將有新組織出現各稱條約皆將予以尊重",
            },
            {
                "region_id": "t_child",
                "label": "title",
                "article_id": "a-wrong-shared",
                "order": 3,
                "bbox": {"x": 0.70, "y": 0.08, "width": 0.04, "height": 0.30},
                "raw_text": "上海兒童節之請命書",
            },
            {
                "region_id": "b_child",
                "label": "body",
                "article_id": "a-other",
                "order": 4,
                "bbox": {"x": 0.64, "y": 0.09, "width": 0.05, "height": 0.45},
                "raw_text": "同胞弄得無家可歸所造成的數萬個災難這次戰事引起的痛苦",
            },
            {
                "region_id": "mast",
                "label": "masthead",
                "article_id": "mast",
                "order": 0,
                "bbox": {"x": 0.1, "y": 0.01, "width": 0.8, "height": 0.04},
                "raw_text": "晶報",
            },
        ]
        units = bind_article_units(regions, direction="vertical-rtl")
        by_title = {u["title_text"]: u for u in units if u.get("title_text")}
        peiping = by_title["北平新組織成立說"]
        child = by_title["上海兒童節之請命書"]
        self.assertEqual("spatial", peiping["bind_method"])
        self.assertEqual("spatial", child["bind_method"])
        self.assertIn("b_peiping", peiping["region_ids"])
        self.assertIn("b_child", child["region_ids"])
        self.assertNotIn("b_child", peiping["region_ids"])
        self.assertNotIn("b_peiping", child["region_ids"])
        self.assertIn("南京失守", peiping["body_text"])
        self.assertIn("無家可歸", child["body_text"])

    def test_article_id_fallback_when_spatial_missing(self):
        regions = [
            {
                "region_id": "r1",
                "label": "title",
                "article_id": "a1",
                "direction": "vertical-rtl",
                "order": 1,
                "bbox": {"x": 0.5, "y": 0.1, "width": 0.04, "height": 0.3},
                "raw_text": "返鄉運動會之籌備",
            },
            {
                "region_id": "r2",
                "label": "body",
                "article_id": "a1",
                "direction": "vertical-rtl",
                "order": 2,
                # 距标题较远，空间邻接失败，应走 article_id 兜底
                "bbox": {"x": 0.20, "y": 0.1, "width": 0.05, "height": 0.5},
                "raw_text": "返鄉運動會籌備處昨已成立",
            },
        ]
        units = bind_article_units(regions, direction="vertical-rtl")
        article = next(u for u in units if u["kind"] == "article")
        self.assertTrue(article["bound"])
        self.assertEqual("article_id", article["bind_method"])
        self.assertEqual("返鄉運動會之籌備", article["title_text"])
        self.assertIn("籌備處", article["body_text"])

    def test_spatial_bind_when_article_id_missing(self):
        regions = [
            {
                "region_id": "t1",
                "label": "title",
                "article_id": "",
                "order": 1,
                "bbox": {"x": 0.60, "y": 0.08, "width": 0.04, "height": 0.25},
                "raw_text": "金華宴",
            },
            {
                "region_id": "b1",
                "label": "body",
                "article_id": "other",
                "order": 2,
                "bbox": {"x": 0.54, "y": 0.09, "width": 0.05, "height": 0.45},
                "raw_text": "本報於金華設宴招待各界人士共商要政",
            },
            {
                "region_id": "b2",
                "label": "body",
                "article_id": "far",
                "order": 3,
                "bbox": {"x": 0.10, "y": 0.09, "width": 0.05, "height": 0.45},
                "raw_text": "遠欄無關正文內容不會被鄰題空間綁定",
            },
        ]
        units = bind_article_units(regions)
        article = next(u for u in units if u["kind"] == "article")
        self.assertEqual("spatial", article["bind_method"])
        self.assertEqual(["t1", "b1"], article["region_ids"])
        unbound = [u for u in units if u["kind"] == "unbound"]
        self.assertEqual(1, len(unbound))
        self.assertIn("遠欄", unbound[0]["body_text"])

    def test_advertisement_not_hard_bound_to_title(self):
        regions = [
            {
                "region_id": "t1",
                "label": "title",
                "article_id": "a1",
                "order": 1,
                "bbox": {"x": 0.4, "y": 0.1, "width": 0.04, "height": 0.2},
                "raw_text": "時評",
            },
            {
                "region_id": "ad1",
                "label": "advertisement",
                "article_id": "a1",
                "order": 2,
                "bbox": {"x": 0.34, "y": 0.1, "width": 0.05, "height": 0.3},
                "raw_text": "百齡機廣告每瓶價洋一元",
            },
        ]
        units = bind_article_units(regions)
        ads = [u for u in units if u["kind"] == "advertisement"]
        self.assertEqual(1, len(ads))
        article = next(u for u in units if u["kind"] == "article")
        self.assertFalse(article["bound"])
        self.assertNotIn("百齡機", article["body_text"])

    def test_body_order_right_to_left_within_unit(self):
        regions = [
            {
                "region_id": "t1",
                "label": "title",
                "article_id": "a1",
                "order": 1,
                "bbox": {"x": 0.70, "y": 0.1, "width": 0.04, "height": 0.3},
                "raw_text": "本報專電",
            },
            {
                "region_id": "b_left",
                "label": "body",
                "article_id": "a1",
                "order": 3,
                "bbox": {"x": 0.55, "y": 0.1, "width": 0.05, "height": 0.5},
                "raw_text": "第二欄續寫本報專電後段內容若干字",
            },
            {
                "region_id": "b_right",
                "label": "body",
                "article_id": "a1",
                "order": 2,
                "bbox": {"x": 0.62, "y": 0.1, "width": 0.05, "height": 0.5},
                "raw_text": "第一欄寫本報專電前段內容若干字",
            },
        ]
        units = bind_article_units(regions)
        article = next(u for u in units if u["kind"] == "article")
        self.assertEqual("spatial", article["bind_method"])
        self.assertEqual(["t1", "b_right", "b_left"], article["region_ids"])
        self.assertIn("第一欄", article["body_text"])
        self.assertIn("第二欄", article["body_text"])

    def test_fragments_go_to_metadata_not_articles(self):
        regions = [
            {
                "region_id": "m1",
                "label": "masthead",
                "article_id": "mast",
                "order": 0,
                "bbox": {"x": 0.4, "y": 0.01, "width": 0.2, "height": 0.05},
                "raw_text": "晶報",
            },
            {
                "region_id": "f1",
                "label": "metadata",
                "article_id": "mast",
                "order": 1,
                "bbox": {"x": 0.2, "y": 0.02, "width": 0.2, "height": 0.04},
                "raw_text": "(二)三期星",
            },
            {
                "region_id": "f2",
                "label": "advertisement",
                "article_id": "adv1",
                "order": 2,
                "bbox": {"x": 0.9, "y": 0.05, "width": 0.02, "height": 0.03},
                "raw_text": "一",
            },
            {
                "region_id": "t1",
                "label": "title",
                "article_id": "a1",
                "order": 3,
                "bbox": {"x": 0.6, "y": 0.1, "width": 0.04, "height": 0.2},
                "raw_text": "金華宴",
            },
            {
                "region_id": "b1",
                "label": "body",
                "article_id": "a1",
                "order": 4,
                "bbox": {"x": 0.54, "y": 0.1, "width": 0.05, "height": 0.4},
                "raw_text": "本報於金華設宴招待各界",
            },
        ]
        units = bind_article_units(regions)
        article_titles = [
            u.get("title_text") for u in units if u.get("kind") == "article"
        ]
        self.assertEqual(["金華宴"], article_titles)
        # 碎片不得独立成 article
        for u in units:
            if u["kind"] == "article":
                self.assertNotEqual("一", u.get("title_text"))
                self.assertNotIn("三期星", u.get("title_text") or "")
        meta_texts = " ".join(
            (u.get("extra_text") or u.get("ordered_text") or "")
            for u in units
            if u.get("kind") in {"metadata", "masthead"}
        )
        self.assertIn("一", meta_texts)
        self.assertIn("三期星", meta_texts)

    def test_duplicate_titles_deduped(self):
        regions = [
            {
                "region_id": "t1",
                "label": "title",
                "article_id": "a1",
                "order": 1,
                "bbox": {"x": 0.70, "y": 0.1, "width": 0.04, "height": 0.25},
                "raw_text": "上海兒童節之請命書",
            },
            {
                "region_id": "t2",
                "label": "title",
                "article_id": "a2",
                "order": 2,
                "bbox": {"x": 0.50, "y": 0.1, "width": 0.04, "height": 0.25},
                "raw_text": "上海兒童節之請命書",
            },
            {
                "region_id": "t3",
                "label": "title",
                "article_id": "a3",
                "order": 3,
                "bbox": {"x": 0.90, "y": 0.1, "width": 0.04, "height": 0.15},
                "raw_text": "之請命書",
            },
            {
                "region_id": "b1",
                "label": "body",
                "article_id": "a1",
                "order": 4,
                "bbox": {"x": 0.64, "y": 0.1, "width": 0.05, "height": 0.4},
                "raw_text": "同胞弄得無家可歸所造成的數萬個災難",
            },
        ]
        units = bind_article_units(regions)
        titles = [
            u.get("title_text")
            for u in units
            if u.get("kind") == "article" and u.get("title_text")
        ]
        self.assertEqual(1, titles.count("上海兒童節之請命書"))
        self.assertNotIn("之請命書", titles)
        self.assertEqual(1, len(titles))

    def test_units_for_prompt_marks_unbound(self):
        regions = [
            {
                "region_id": "t1",
                "label": "title",
                "article_id": "solo",
                "order": 1,
                "bbox": {"x": 0.5, "y": 0.1, "width": 0.04, "height": 0.2},
                "raw_text": "孤題",
            }
        ]
        compact = units_for_prompt(bind_article_units(regions))
        self.assertEqual(1, len(compact))
        self.assertFalse(compact[0]["bound"])
        self.assertIn("未绑定", compact[0]["note"])

    def test_reject_wide_body_as_spatial_neighbor(self):
        """过宽跨栏 body 不得仅凭边相碰被空间绑定。"""
        regions = [
            {
                "region_id": "t1",
                "label": "title",
                "article_id": "",
                "order": 1,
                "bbox": {"x": 0.80, "y": 0.1, "width": 0.04, "height": 0.2},
                "raw_text": "短題",
            },
            {
                "region_id": "wide",
                "label": "body",
                "article_id": "x",
                "order": 2,
                "bbox": {"x": 0.10, "y": 0.1, "width": 0.68, "height": 0.5},
                "raw_text": "這是被誤劃的跨欄超寬正文框內容" * 3,
            },
        ]
        units = bind_article_units(regions)
        article = next(u for u in units if u["kind"] == "article")
        self.assertNotEqual("spatial", article["bind_method"])
        self.assertNotIn("wide", article["region_ids"])


if __name__ == "__main__":
    unittest.main()

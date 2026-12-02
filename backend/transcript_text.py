"""誊录稿正文选择：完整保留 OCR 原文，低置信处简单标注。

原则（客观、完整、简单）：
- OCR 识别出什么就放什么（含〔待辨〕与低置信字），不因置信度低丢正文
- 不对 articles 做 AI 补录优先；corrected_text 若丢正文则回退 OCR
- 低置信区域前加一行注释，提醒读者该段可能不准
"""

from __future__ import annotations

from typing import Dict, List, Sequence

from ai_service import UNCERTAIN_MARK

# 区域置信度低于此值 → 在段前加低置信标注
LOW_CONFIDENCE_THRESHOLD = 0.50
LOW_CONFIDENCE_NOTE = "【以下区域 OCR 置信度较低，可能存在识别误差】"


def articles_to_transcript(articles: Sequence[Dict] | None) -> str:
    """按 title → subtitle → body 拼接；篇与篇之间空行分隔（仅作兜底）。"""
    parts: List[str] = []
    for article in articles or []:
        if not isinstance(article, dict):
            continue
        chunk: List[str] = []
        title = str(article.get("title") or "").strip()
        subtitle = str(article.get("subtitle") or "").strip()
        body = str(
            article.get("body")
            or article.get("text")
            or article.get("content")
            or ""
        ).strip()
        if title:
            chunk.append(title)
        if subtitle:
            chunk.append(subtitle)
        if body:
            chunk.append(body)
        if chunk:
            parts.append("\n".join(chunk))
    return "\n\n".join(parts)


def _region_order(region: Dict) -> int:
    try:
        return int(region.get("order") or 0)
    except (TypeError, ValueError):
        return 0


def _region_confidence(region: Dict) -> float:
    try:
        return float(region.get("confidence") or 1.0)
    except (TypeError, ValueError):
        return 1.0


def _region_ocr_text(region: Dict) -> str:
    return str(
        region.get("raw_text") or region.get("final_region_text") or ""
    ).strip()


def regions_to_ocr_transcript(
    regions: Sequence[Dict] | None,
    *,
    annotate_low_confidence: bool = True,
    low_confidence_threshold: float = LOW_CONFIDENCE_THRESHOLD,
) -> str:
    """按 order 拼接各区域 OCR 原文；低置信区域前加标注行。"""
    parts: List[str] = []
    for region in sorted(regions or [], key=_region_order):
        text = _region_ocr_text(region)
        if not text:
            continue
        if (
            annotate_low_confidence
            and _region_confidence(region) < low_confidence_threshold
        ):
            parts.append(f"{LOW_CONFIDENCE_NOTE}\n{text}")
        else:
            parts.append(text)
    return "\n\n".join(parts)


def _han_compact(text: str) -> str:
    return "".join(ch for ch in str(text or "") if "\u4e00" <= ch <= "\u9fff")


def _title_missing_from_text(title: str, text: str) -> bool:
    compact_title = _han_compact(title)
    if not compact_title:
        return False
    compact_text = _han_compact(text)
    overlap = sum(1 for ch in compact_title if ch in compact_text)
    return overlap < max(2, (len(compact_title) + 1) // 2)


def ensure_titles_in_transcript(text: str, articles: Sequence[Dict] | None) -> str:
    """把聚合得到、但 OCR 直出稿里缺失的标题补进誊录稿开头。"""
    base = str(text or "").strip()
    missing: List[str] = []
    seen = set()
    for article in articles or []:
        if not isinstance(article, dict):
            continue
        title = str(article.get("title") or "").strip()
        if not title or title in seen:
            continue
        seen.add(title)
        if _title_missing_from_text(title, base):
            missing.append(title)
    if not missing:
        return base
    return "\n\n".join(missing + ([base] if base else []))


def choose_transcript_text(
    page: Dict | None,
    ocr_page: Dict | None = None,
) -> str:
    """为单页选择写入誊录稿的正文。

    优先级：
    1. 人工已改 → ``corrected_text``
    2. OCR 区域拼接（含低置信标注）——完整保留识别结果
    3. 页级 ``raw_text``（OCR）
    4. ``corrected_text``（无 OCR 时）
    5. articles 拼接（最后兜底）
    最后：把聚合得到但 OCR 稿缺失的标题补进正文，避免标题裁偏后整页丢题。
    """
    page = page or {}
    ocr_page = ocr_page or {}
    corrected = str(page.get("corrected_text") or "")
    # 人工修订：优先 corrected_text；否则用页级 raw_text（update_ocr_text 场景）
    if page.get("manually_edited"):
        return corrected or str(page.get("raw_text") or "").strip()
    if ocr_page.get("manually_edited"):
        return str(ocr_page.get("raw_text") or corrected or "").strip()

    articles = page.get("articles") or []
    regions = page.get("regions") or ocr_page.get("regions") or []
    ocr_from_regions = regions_to_ocr_transcript(regions)
    ocr_page_raw = str(ocr_page.get("raw_text") or page.get("raw_text") or "").strip()
    ocr_full = ocr_from_regions or ocr_page_raw

    if ocr_full:
        # 默认以 OCR 为准；若聚合稿明显更少〔待辨〕且篇幅未塌缩/未虚增，则采用聚合稿。
        ocr_out = ensure_titles_in_transcript(ocr_full, articles)
        agg = corrected.strip()
        if agg:
            ocr_pending = ocr_out.count(UNCERTAIN_MARK)
            agg_pending = agg.count(UNCERTAIN_MARK)
            ocr_len = len(_han_compact(ocr_out))
            agg_len = len(_han_compact(agg))
            # 上限 1.5x：挡住「填字」被理解成扩写正文的虚增稿
            if (
                agg_pending < ocr_pending
                and agg_len >= int(0.55 * max(1, ocr_len))
                and agg_len <= int(1.5 * max(1, ocr_len))
            ):
                return ensure_titles_in_transcript(agg, articles)
        return ocr_out

    if corrected.strip():
        return ensure_titles_in_transcript(corrected, articles)

    return articles_to_transcript(articles)

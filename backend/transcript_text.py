"""誊录稿正文选择：优先 articles 拼接，乱码/低质量时回退 corrected_text。

视觉聚合常返回完整 ``articles``（title/subtitle/body），但 ``corrected_text``
只含标题或 OCR 可靠片段。写 ``corrected.txt`` 时应走本模块，避免正文丢失。
"""

from __future__ import annotations

import re
from typing import Dict, List, Sequence

from ai_service import UNCERTAIN_MARK

# 〔待辨〕占「字形单元」比例超过此值 → 视为低质量，回退 corrected_text
UNCERTAIN_RATIO_THRESHOLD = 0.30
# articles 拼接结果短于 corrected_text 的此比例 → 回退
SHORT_RATIO_THRESHOLD = 0.60
# 非中文异常字符（假名等）占紧凑字符比例超过此值 → 回退
ABNORMAL_RATIO_THRESHOLD = 0.08

# 日文假名、半角假名等（民国报纸正文不应大量出现）
_ABNORMAL_CHAR_RE = re.compile(
    r"["
    r"\u3040-\u309F"  # Hiragana
    r"\u30A0-\u30FF"  # Katakana
    r"\u31F0-\u31FF"  # Katakana Phonetic Extensions
    r"\uFF65-\uFF9F"  # Halfwidth Katakana
    r"]"
)


def articles_to_transcript(articles: Sequence[Dict] | None) -> str:
    """按 title → subtitle → body 拼接；篇与篇之间空行分隔。"""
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


def _compact(text: str) -> str:
    return "".join(ch for ch in str(text or "") if not ch.isspace())


def _uncertain_unit_ratio(text: str) -> float:
    """〔待辨〕出现次数 / (其余紧凑字数 + 待辨次数)。"""
    mark = UNCERTAIN_MARK
    count = str(text or "").count(mark)
    if count <= 0:
        return 0.0
    remainder = _compact(str(text or "").replace(mark, ""))
    units = len(remainder) + count
    return count / max(1, units)


def _abnormal_char_ratio(text: str) -> float:
    compact = _compact(text)
    if not compact:
        return 0.0
    # 去掉〔待辨〕再计，避免标记本身干扰
    cleaned = compact.replace(UNCERTAIN_MARK, "")
    if not cleaned:
        return 0.0
    bad = len(_ABNORMAL_CHAR_RE.findall(cleaned))
    return bad / max(1, len(cleaned))


def transcript_quality_flags(joined: str, corrected_text: str = "") -> List[str]:
    """返回低质量信号标签（空列表 = 可采纳 articles 拼接结果）。"""
    flags: List[str] = []
    joined = str(joined or "")
    corrected = str(corrected_text or "")
    if not joined.strip():
        flags.append("empty_articles")
        return flags

    uncertain_ratio = _uncertain_unit_ratio(joined)
    if uncertain_ratio > UNCERTAIN_RATIO_THRESHOLD:
        flags.append(f"uncertain_ratio={uncertain_ratio:.2f}")

    joined_len = len(_compact(joined))
    corrected_len = len(_compact(corrected))
    if corrected_len > 0 and joined_len < SHORT_RATIO_THRESHOLD * corrected_len:
        flags.append(
            f"shorter_than_corrected={joined_len}/{corrected_len}"
        )

    abnormal = _abnormal_char_ratio(joined)
    if abnormal > ABNORMAL_RATIO_THRESHOLD:
        flags.append(f"abnormal_chars={abnormal:.2f}")

    return flags


def choose_transcript_text(page: Dict | None) -> str:
    """为单页选择写入誊录稿的正文。

    优先级：
    1. 人工已改 → ``corrected_text``
    2. ``articles`` 拼接（质量可接受）
    3. ``corrected_text``
    4. 空字符串
    """
    page = page or {}
    corrected = str(page.get("corrected_text") or "")
    if page.get("manually_edited"):
        return corrected

    joined = articles_to_transcript(page.get("articles") or [])
    if not joined.strip():
        return corrected

    flags = transcript_quality_flags(joined, corrected)
    if flags:
        # 低质量：有 corrected_text 则回退；否则仍用拼接（总好过空白）
        return corrected if corrected.strip() else joined
    return joined

"""确定性拼接 + 单字校对防幻觉对齐校验。

聚合层原则：
1. articles / corrected_text 由 article_binder 单元确定性拼接 OCR 原文生成；
2. LLM 只允许单字替换与填〔待辨〕；
3. 校对输出必须通过对齐校验，否则回退 OCR 原文。
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

from layout_engine import title_hint_from_notes

UNCERTAIN_MARK = "〔待辨〕"
# 占位：把〔待辨〕压成单槽，便于字数对齐
_SLOT = "\ufffc"
# ≥ 此长度的连续新串若不在原文可解释范围内 → 编造
HALLUCINATION_SPAN = 5
# 校对后紧凑字数相对 OCR 允许偏差（〔待辨〕填字会缩短；禁大幅增减）
MAX_LEN_DELTA_RATIO = 0.08
MAX_LEN_DELTA_ABS = 8


def _compact(text: str) -> str:
    return "".join(ch for ch in str(text or "") if not ch.isspace())


def normalize_uncertain(text: str) -> str:
    """〔待辨〕→ 单槽占位，便于与填字后文本对齐。"""
    return str(text or "").replace(UNCERTAIN_MARK, _SLOT)


def resolve_unit_title(unit: Dict) -> str:
    """标题 = OCR title_text；空则用 title_hint/notes，绝不编造。"""
    title = str(unit.get("title_text") or "").strip()
    if title:
        return title
    hint_raw = str(unit.get("title_hint") or "").strip()
    if hint_raw:
        extracted = title_hint_from_notes(hint_raw)
        if extracted:
            return extracted
        # 短 hint 本身可能就是标题措辞
        if 1 < len(hint_raw) <= 20:
            return hint_raw
    return ""


def assemble_articles_from_units(
    units: Sequence[Dict],
    *,
    direction: str = "vertical-rtl",
) -> Dict:
    """由绑定单元确定性生成 articles + corrected_text（纯 OCR 拼接）。"""
    articles: List[Dict] = []
    for index, unit in enumerate(units or [], 1):
        if not isinstance(unit, dict):
            continue
        title = resolve_unit_title(unit)
        subtitle = str(unit.get("subtitle_text") or "").strip()
        body = str(unit.get("body_text") or "").strip()
        extra = str(unit.get("extra_text") or "").strip()
        kind = str(unit.get("kind") or "")
        # masthead/metadata/ad 等无 body 时用 extra / ordered 兜底，仍是 OCR 原文
        if not body and extra:
            body = extra
        elif body and extra and extra not in body:
            body = f"{body}\n{extra}".strip()
        if not title and not subtitle and not body:
            continue
        # 新闻标题无正文：降级为无标题正文/元数据，禁止空壳标题篇
        if (
            title
            and not body
            and not subtitle
            and kind in {"article", "unbound", ""}
        ):
            articles.append(
                {
                    "id": str(unit.get("unit_id") or f"unit-{index}"),
                    "title": "",
                    "subtitle": "",
                    "body": title,
                    "direction": str(unit.get("direction") or direction),
                    "kind": "metadata",
                    "bound": True,
                    "bind_method": "empty_title_demote",
                }
            )
            continue
        articles.append(
            {
                "id": str(unit.get("unit_id") or f"unit-{index}"),
                "title": title,
                "subtitle": subtitle,
                "body": body,
                "direction": str(unit.get("direction") or direction),
                "kind": kind,
                "bound": bool(unit.get("bound")),
                "bind_method": str(unit.get("bind_method") or ""),
            }
        )

    articles, dedupe_notes = _dedupe_article_titles(articles)
    articles, empty_notes = _drop_empty_titled_articles(articles)
    dedupe_notes.extend(empty_notes)
    parts: List[str] = []
    for article in articles:
        chunk = "\n".join(
            p
            for p in (
                article.get("title") or "",
                article.get("subtitle") or "",
                article.get("body") or "",
            )
            if p
        )
        if chunk:
            parts.append(chunk)

    return {
        "articles": articles,
        "corrected_text": "\n\n".join(parts),
        "corrections": [],
        "warnings": list(dedupe_notes),
        "transcription_mode": "deterministic-assemble",
    }


def _norm_title_key(text: str) -> str:
    s = re.sub(r"[\s\u3000　]+", "", text or "")
    s = re.sub(r"[【】\[\]（）\(\)：:、，,。\.！!？?·・\-—_]+", "", s)
    return s


def _dedupe_article_titles(articles: List[Dict]) -> Tuple[List[Dict], List[str]]:
    """同一标题只保留正文更长的一篇；重复篇改空标题并入 warnings。"""
    notes: List[str] = []
    best: Dict[str, int] = {}
    for idx, article in enumerate(articles):
        key = _norm_title_key(str(article.get("title") or ""))
        if not key:
            continue
        body_len = len(_compact(str(article.get("body") or "")))
        if key not in best or body_len > len(
            _compact(str(articles[best[key]].get("body") or ""))
        ):
            best[key] = idx
    out: List[Dict] = []
    for idx, article in enumerate(articles):
        item = dict(article)
        key = _norm_title_key(str(item.get("title") or ""))
        if key and best.get(key) != idx:
            notes.append(f"重复标题已去重：{item.get('title')}")
            item["title"] = ""
        out.append(item)
    return out, notes


def _drop_empty_titled_articles(articles: List[Dict]) -> Tuple[List[Dict], List[str]]:
    """兜底：有标题无正文的新闻篇降级，避免验收出现 0 字正文。"""
    notes: List[str] = []
    out: List[Dict] = []
    for article in articles:
        item = dict(article)
        kind = str(item.get("kind") or "").lower()
        title = str(item.get("title") or "").strip()
        body = str(item.get("body") or "").strip()
        subtitle = str(item.get("subtitle") or "").strip()
        if (
            title
            and not body
            and not subtitle
            and kind not in {"masthead", "metadata", "advertisement", "caption", "notice"}
        ):
            notes.append(f"空正文标题已降级：{title}")
            item["title"] = ""
            item["body"] = title
            item["kind"] = "metadata"
        out.append(item)
    return out, notes


def _hamming_le(a: str, b: str, max_dist: int) -> bool:
    if len(a) != len(b):
        return False
    dist = 0
    for x, y in zip(a, b):
        if x == y:
            continue
        dist += 1
        if dist > max_dist:
            return False
    return True


def span_explainable_by_source(
    span: str,
    source_compact: str,
    *,
    max_subs: int = 1,
) -> bool:
    """span 是否可被 OCR 原文解释：精确子串，或等长窗口内 ≤max_subs 处单字差。"""
    if not span:
        return True
    if span in source_compact:
        return True
    n = len(span)
    if n > len(source_compact):
        return False
    # 〔待辨〕槽位：允许与任意单字对齐
    for i in range(0, len(source_compact) - n + 1):
        window = source_compact[i : i + n]
        dist = 0
        ok = True
        for a, b in zip(span, window):
            if a == b or a == _SLOT or b == _SLOT:
                continue
            dist += 1
            if dist > max_subs:
                ok = False
                break
        if ok:
            return True
    return False


def find_hallucinated_spans(
    candidate: str,
    source: str,
    *,
    min_span: int = HALLUCINATION_SPAN,
) -> List[Tuple[int, int, str]]:
    """找出 candidate 中无法用 source 解释的 ≥min_span 连续片段（紧凑坐标）。"""
    src = normalize_uncertain(_compact(source))
    cand = normalize_uncertain(_compact(candidate))
    if not cand:
        return []
    hits: List[Tuple[int, int, str]] = []
    i = 0
    n = len(cand)
    while i < n:
        # 找从 i 起最长的「不可解释」前缀
        if span_explainable_by_source(cand[i : i + 1], src, max_subs=0) or (
            i + 1 <= n and span_explainable_by_source(cand[i : i + 1], src, max_subs=1)
        ):
            # 单字总能被「单字替换」解释；从这里扩展窗口检测整块编造
            pass
        # 扫描以 i 为起点的窗口
        explained = False
        # 若 cand[i:i+min_span] 可解释，前进
        if i + min_span <= n:
            window = cand[i : i + min_span]
            if span_explainable_by_source(window, src, max_subs=1):
                i += 1
                explained = True
            else:
                # 扩展到连续不可解释段的末尾
                end = i + min_span
                while end < n:
                    longer = cand[i : end + 1]
                    if span_explainable_by_source(longer, src, max_subs=1):
                        break
                    end += 1
                hits.append((i, end, cand[i:end]))
                i = end
                explained = True
        if not explained:
            i += 1
    return hits


def length_ok(source: str, candidate: str) -> bool:
    """字数须接近：仅允许〔待辨〕填字带来的缩短等极少量差异。"""
    src = normalize_uncertain(_compact(source))
    cand = normalize_uncertain(_compact(candidate))
    if not src and not cand:
        return True
    if not src:
        return len(cand) <= MAX_LEN_DELTA_ABS
    delta = abs(len(cand) - len(src))
    budget = max(MAX_LEN_DELTA_ABS, int(len(src) * MAX_LEN_DELTA_RATIO))
    # 〔待辨〕填字：每个槽位 OCR 侧已是 1 槽；填后仍是 1，不应膨胀
    return delta <= budget


def proofread_passes_guard(source: str, candidate: str) -> Tuple[bool, str]:
    """校对稿是否通过防幻觉校验。返回 (ok, reason)。

    不用 SequenceMatcher 做主判定：重复汉字上 opcode 会把单字替换误判成大段 insert。
    以字数门控 + ≥5 字滑动窗口可解释性为准。
    """
    if candidate is None:
        return False, "空校对输出"
    src = str(source or "")
    cand = str(candidate or "")
    if not _compact(cand):
        return (not _compact(src)), "校对输出为空"
    if not length_ok(src, cand):
        return False, "校对后字数偏离 OCR 原文"
    spans = find_hallucinated_spans(cand, src)
    if spans:
        sample = spans[0][2][:20]
        return False, f"发现原文没有的连续片段「{sample}」"
    return True, ""


def apply_proofread_or_fallback(
    source: str,
    candidate: Optional[str],
) -> Tuple[str, bool, str]:
    """通过校验则用校对稿，否则回退 OCR。返回 (text, used_proofread, reason)。"""
    if candidate is None:
        return str(source or ""), False, "无校对输出"
    ok, reason = proofread_passes_guard(source, candidate)
    if ok:
        return str(candidate), True, ""
    return str(source or ""), False, reason or "未通过防幻觉校验"


def merge_proofread_into_base(
    base: Dict,
    proofread: Dict | None,
) -> Dict:
    """把 LLM 校对结果合入确定性底稿；失败篇回退 OCR。"""
    result = {
        "articles": [dict(a) for a in (base.get("articles") or [])],
        "corrected_text": str(base.get("corrected_text") or ""),
        "corrections": list((proofread or {}).get("corrections") or []),
        "warnings": list(base.get("warnings") or []),
        "transcription_mode": "deterministic+proofread",
    }
    if proofread:
        for key in ("ai_backend", "ai_model"):
            if key in proofread:
                result[key] = proofread[key]
        for w in proofread.get("warnings") or []:
            if w not in result["warnings"]:
                result["warnings"].append(w)

    if not proofread:
        result["transcription_mode"] = "deterministic-assemble"
        return result

    pr_articles = {
        str(a.get("id") or ""): a
        for a in (proofread.get("articles") or [])
        if isinstance(a, dict)
    }
    fallback_n = 0
    for article in result["articles"]:
        aid = str(article.get("id") or "")
        pr = pr_articles.get(aid)
        if not pr:
            # 尝试按下标/标题弱匹配
            continue
        # 标题：禁止 LLM 改写；仅当底稿空且校对非空时仍不采用编造标题
        # （标题已由 OCR/hint 定死）
        body_src = str(article.get("body") or "")
        body_pr = str(pr.get("body") or pr.get("text") or pr.get("content") or "")
        body_out, used, reason = apply_proofread_or_fallback(body_src, body_pr)
        article["body"] = body_out
        if not used and body_pr and _compact(body_pr) != _compact(body_src):
            fallback_n += 1
            msg = f"单元 {aid} 校对未通过对齐校验，已回退 OCR 正文"
            if reason:
                msg += f"（{reason}）"
            if msg not in result["warnings"]:
                result["warnings"].append(msg)

        sub_src = str(article.get("subtitle") or "")
        sub_pr = str(pr.get("subtitle") or "")
        if sub_pr and sub_src:
            sub_out, used_sub, _ = apply_proofread_or_fallback(sub_src, sub_pr)
            article["subtitle"] = sub_out
            if not used_sub:
                fallback_n += 1

    # 全文：优先按篇重建；再与 LLM corrected_text 做总校验
    rebuilt = _rebuild_corrected_text(result["articles"])
    llm_full = str(proofread.get("corrected_text") or "")
    if llm_full and _compact(llm_full) == _compact(rebuilt):
        full_out = rebuilt
    else:
        full_out, used_full, reason_full = apply_proofread_or_fallback(
            rebuilt, llm_full if llm_full else rebuilt
        )
        if not used_full and llm_full:
            fallback_n += 1
            msg = "全文校对未通过对齐校验，已用确定性拼接稿"
            if reason_full:
                msg += f"（{reason_full}）"
            if msg not in result["warnings"]:
                result["warnings"].append(msg)
            full_out = rebuilt
        elif used_full and llm_full:
            # 即使全文过了，仍以分篇 guarded body 重建，避免篇序被 LLM 调乱
            full_out = rebuilt
    result["corrected_text"] = full_out

    if fallback_n:
        result["transcription_mode"] = "deterministic+proofread-fallback"
    elif not any(
        _compact(str(a.get("body") or ""))
        != _compact(
            str(
                (pr_articles.get(str(a.get("id") or "")) or {}).get("body")
                or (pr_articles.get(str(a.get("id") or "")) or {}).get("text")
                or ""
            )
        )
        for a in result["articles"]
        if str(a.get("id") or "") in pr_articles
    ):
        # 校对未改字也算成功路径
        pass

    result["proofread_fallback_count"] = fallback_n
    return result


def _rebuild_corrected_text(articles: Sequence[Dict]) -> str:
    parts: List[str] = []
    for article in articles or []:
        if not isinstance(article, dict):
            continue
        chunk = "\n".join(
            p
            for p in (
                str(article.get("title") or "").strip(),
                str(article.get("subtitle") or "").strip(),
                str(article.get("body") or "").strip(),
            )
            if p
        )
        if chunk:
            parts.append(chunk)
    return "\n\n".join(parts)


def ocr_char_count_from_units(units: Sequence[Dict]) -> int:
    total = 0
    for unit in units or []:
        total += len(_compact(str(unit.get("ordered_text") or "")))
    return total

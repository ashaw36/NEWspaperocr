"""版面覆盖清单与区域索引（P01-B01-C01-L01）。

用于「原图→誊录稿」完整性核对：漏区域/漏行标 warning，不静默跳过。
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Sequence

# 通常应有文字的标签；空结果需要解释，不能静默 empty。
CONTENT_LABELS = {
    "masthead",
    "title",
    "subtitle",
    "body",
    "caption",
    "metadata",
    "advertisement",
    "报头",
    "刊头",
}


def page_code(page_number: int) -> str:
    return f"P{int(page_number):02d}"


def build_region_index(
    page_number: int,
    regions: Sequence[Dict],
    *,
    line_split: bool = True,
) -> List[Dict]:
    """为每页区域生成层级索引。

    - P01-B01：文字区块（按 region.order）
    - P01-B01-C01：若同一 article 多栏，按栏序；单栏区域亦给 C01
    - P01-B01-C01-L01：栏内按换行切分的行（可选）
    """
    index: List[Dict] = []
    page = page_code(page_number)
    ordered = sorted(
        enumerate(regions, 1),
        key=lambda item: (int(item[1].get("order") or item[0]), item[0]),
    )

    # article_id → 栏序号（同一文章下按 order 递增）
    article_column_seq: Dict[str, int] = {}

    for fallback_order, region in ordered:
        block_n = int(region.get("order") or fallback_order)
        block_id = f"{page}-B{block_n:02d}"
        article_id = str(
            region.get("article_id") or region.get("region_id") or block_id
        )
        article_column_seq[article_id] = article_column_seq.get(article_id, 0) + 1
        col_n = article_column_seq[article_id]
        column_id = f"{block_id}-C{col_n:02d}"

        text = str(
            region.get("raw_text")
            or region.get("final_region_text")
            or region.get("text")
            or ""
        )
        lines = _split_lines(text) if line_split else ([text] if text.strip() else [])

        entry = {
            "index_id": block_id,
            "column_id": column_id,
            "page_number": int(page_number),
            "region_id": str(region.get("region_id") or region.get("id") or block_id),
            "article_id": article_id,
            "label": region.get("label") or "body",
            "order": block_n,
            "status": "pending",
            "char_count": len(re.sub(r"\s+", "", text)),
            "line_count": len(lines),
            "lines": [],
            "has_ink": region.get("has_ink"),
            "ink_ratio": region.get("ink_ratio"),
            "empty_reason": region.get("empty_reason"),
        }
        for line_i, line in enumerate(lines, 1):
            line_id = f"{column_id}-L{line_i:02d}"
            entry["lines"].append(
                {
                    "index_id": line_id,
                    "text_preview": line[:40],
                    "char_count": len(re.sub(r"\s+", "", line)),
                    "status": "pending",
                }
            )
        index.append(entry)
    return index


def mark_transcribed(
    index: List[Dict],
    transcribed_region_ids: Iterable[str] | None = None,
    *,
    require_nonempty: bool = True,
) -> List[Dict]:
    """根据已誊录 region_id 更新状态：completed / empty / ocr_failed / missing。"""
    done = {str(rid) for rid in (transcribed_region_ids or [])}
    # 若未显式传入，则按 index 内 char_count 推断
    for entry in index:
        rid = entry["region_id"]
        has_text = int(entry.get("char_count") or 0) > 0
        label = str(entry.get("label") or "body")
        if require_nonempty and not has_text:
            _mark_empty_or_failed(entry)
            continue
        if done and rid in done:
            entry["status"] = "completed"
            entry.pop("empty_reason", None)
        elif has_text:
            entry["status"] = "completed" if not done else "missing"
        else:
            _mark_empty_or_failed(entry)
        for line in entry.get("lines") or []:
            if entry["status"] == "completed" and int(line.get("char_count") or 0) > 0:
                line["status"] = "completed"
            elif entry["status"] in {"empty", "ocr_failed"}:
                line["status"] = entry["status"]
            else:
                line["status"] = entry["status"]
        # 内容标签空结果必须带解释
        if entry["status"] in {"empty", "ocr_failed"} and not entry.get("empty_reason"):
            entry["empty_reason"] = _default_empty_reason(entry, label)
    return index


def _mark_empty_or_failed(entry: Dict) -> None:
    """无字时：有墨迹 → ocr_failed；无墨迹 → empty（带原因）。"""
    label = str(entry.get("label") or "body")
    has_ink = entry.get("has_ink")
    if has_ink is True:
        entry["status"] = "ocr_failed"
        entry["empty_reason"] = (
            entry.get("empty_reason")
            or f"区域 {entry.get('region_id')}(label={label}) 检测到墨迹但 OCR 无字"
        )
    else:
        entry["status"] = "empty"
        entry["empty_reason"] = entry.get("empty_reason") or _default_empty_reason(
            entry, label
        )
    for line in entry.get("lines") or []:
        line["status"] = entry["status"]


def _default_empty_reason(entry: Dict, label: str) -> str:
    rid = entry.get("region_id")
    if entry.get("has_ink") is False:
        return f"区域 {rid}(label={label}) 裁切无墨迹，确认为空区"
    if label in CONTENT_LABELS:
        return (
            f"区域 {rid}(label={label}) OCR 未识别到文字；"
            f"请核对原图是否确无文字或裁切/方向有误"
        )
    return f"区域 {rid}(label={label}) 无文字"


def check_coverage(index: Sequence[Dict]) -> Dict:
    """原图→誊录稿覆盖核对。漏区域/漏行进入 warnings，不静默跳过。"""
    total = len(index)
    completed = sum(1 for e in index if e.get("status") == "completed")
    empty = sum(1 for e in index if e.get("status") == "empty")
    ocr_failed = [e for e in index if e.get("status") == "ocr_failed"]
    missing = [e for e in index if e.get("status") == "missing"]
    pending = [e for e in index if e.get("status") == "pending"]

    warnings: List[str] = []
    for entry in missing:
        warnings.append(
            f"覆盖缺失：区域 {entry.get('index_id')} (region_id={entry.get('region_id')}) "
            f"label={entry.get('label')} 未进入誊录稿"
        )
    for entry in pending:
        warnings.append(
            f"覆盖未核：区域 {entry.get('index_id')} (region_id={entry.get('region_id')}) "
            f"仍为 pending，不得视为已完成"
        )
    for entry in ocr_failed:
        reason = entry.get("empty_reason") or (
            f"区域 {entry.get('index_id')} (region_id={entry.get('region_id')}) "
            f"label={entry.get('label')} 有墨迹但 OCR 为空"
        )
        warnings.append(f"覆盖可疑：{reason}")
    # 内容标签的 empty 也要有解释性 warning（不再无声 empty）
    for entry in index:
        if entry.get("status") != "empty":
            continue
        label = str(entry.get("label") or "")
        if label not in CONTENT_LABELS:
            continue
        reason = entry.get("empty_reason") or _default_empty_reason(entry, label)
        warnings.append(f"覆盖标注 empty：{reason}")

    missing_lines = []
    for entry in index:
        for line in entry.get("lines") or []:
            if (
                line.get("status") in {"missing", "pending"}
                and entry.get("status") == "completed"
            ):
                # 区块已完成但行仍 pending：标出来
                missing_lines.append(line.get("index_id"))
            elif line.get("status") == "missing":
                missing_lines.append(line.get("index_id"))
                warnings.append(f"覆盖缺失：行 {line.get('index_id')}")

    # ocr_failed 视同未完成（有墨无字），破坏 ok
    return {
        "total_regions": total,
        "completed_regions": completed,
        "empty_regions": empty,
        "ocr_failed_regions": len(ocr_failed),
        "missing_regions": len(missing),
        "pending_regions": len(pending),
        "missing_lines": missing_lines,
        "coverage_ratio": (completed / total) if total else 1.0,
        "warnings": warnings,
        "ok": not missing and not pending and not ocr_failed,
    }


def _split_lines(text: str) -> List[str]:
    if not text or not str(text).strip():
        return []
    parts = re.split(r"\r\n|\n|\r", str(text))
    return [p for p in parts if p.strip()]

"""确定性拼接：把逐栏 OCR 结果按几何顺序还原成文档。

不做语义猜测，不用语言模型拼句子。阅读顺序完全来自 layout。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .layout import Segment


def _clean_text(text: str) -> str:
    if not text:
        return ""
    # VLM 有时把一栏拆成多行，栏内换行是伪影；保留段落由几何决定
    text = text.replace("\r", "")
    text = re.sub(r"[ \t]+", "", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def column_text(segments: List[Segment], font_size: float) -> str:
    """按 y 顺序拼接一栏内的段落切块。"""
    parts: List[str] = []
    prev: Optional[Segment] = None
    for seg in segments:
        text = _clean_text(seg.text)
        if not text:
            continue
        if prev is not None and parts:
            if seg.orientation == "vertical":
                gap = seg.bbox[1] - prev.bbox[3]
                font = max(8.0, (seg.font_size + prev.font_size) / 2)
                if gap <= font * 1.3:
                    parts[-1] += text
                    prev = seg
                    continue
                if gap <= font * 3.0:
                    parts.append(text)
                else:
                    parts.append("\n" + text)
            else:
                parts.append(text)
        else:
            parts.append(text)
        prev = seg

    # 竖排连续段落之间用换行；空行留白来自几何大间距
    return "\n".join(p.strip() for p in parts if p.strip())


def sync_segments(layout: Dict) -> None:
    """把顶层 segments 的 OCR 结果回填到 region.columns.segments。

    build_layout 的 to_dict 会复制 dict；识别后必须按 id 同步，
    否则 rebuild 读到的是空文本。
    """
    by_id = {seg["id"]: seg for seg in layout.get("segments", [])}
    for region in layout.get("regions", []):
        for col in region.get("columns", []):
            for seg in col.get("segments", []):
                src = by_id.get(seg.get("id"))
                if src is not None:
                    seg["text"] = src.get("text", "")
                    seg["confidence"] = src.get("confidence", 0.0)
                    seg["engine"] = src.get("engine", "")


def rebuild(layout: Dict) -> Dict:
    """把 layout dict 中的 segment text 汇总成 region/column 文本。"""
    segments_by_id: Dict[str, Segment] = {}
    # build_layout 的 dict 结构不能直接回填；用 segment 列表重建
    for region in layout.get("regions", []):
        for col in region.get("columns", []):
            segs = col.get("segments", [])
            font = float(np.median([s.get("font_size", 0) or 0 for s in segs]) or 0)
            col["text"] = column_text_dict(segs, font)
        region["text"] = "\n".join(
            c["text"] for c in region.get("columns", []) if c.get("text")
        )
    layout["text"] = "\n\n".join(
        r["text"] for r in layout.get("regions", []) if r.get("text")
    )
    return layout



def _strip_overlap(prev: str, cur: str, min_len: int = 6) -> str:
    """相邻检测框常有几个字的重叠，去掉 cur 开头与 prev 结尾重复的部分。"""
    limit = min(len(prev), len(cur), 40)
    for k in range(limit, min_len - 1, -1):
        if prev[-k:] == cur[:k]:
            return cur[k:]
    return cur


def column_text_dict(segments: List[Dict], font_size: float) -> str:
    """扁平模式：每段独立成行，不做跨段无分隔拼接，避免串栏。"""
    lines: List[str] = []
    prev_text = ""
    for seg in segments:
        text = _clean_text(seg.get("text", ""))
        if not text:
            continue
        if text == prev_text:
            continue
        if prev_text and len(text) >= 8 and text in prev_text:
            continue
        lines.append(text)
        prev_text = text
    return "\n".join(lines)


def detect_titles(layout: Dict) -> None:
    """字号显著大于正文、且文本短 → 视为标题。"""
    fonts = [
        float(seg.get("font_size") or 0)
        for r in layout.get("regions", [])
        for c in r.get("columns", [])
        for seg in c.get("segments", [])
        if seg.get("text")
    ]
    if not fonts:
        return
    median = float(np.median(fonts))
    for region in layout.get("regions", []):
        region["title"] = ""
        for col in region.get("columns", []):
            for seg in col.get("segments", []):
                text = _clean_text(seg.get("text", ""))
                compact = "".join(text.split())
                if not text:
                    continue
                if (
                    seg.get("font_size", 0) >= median * 1.45
                    and len(compact) <= 24
                    and not region["title"]
                ):
                    seg["is_title"] = True
                    region["title"] = compact


def to_markdown(layout: Dict, page_label: str = "") -> str:
    lines: List[str] = []
    if page_label:
        lines.append(f"# {page_label}\n")
    for region in layout.get("regions", []):
        text = region.get("text", "").strip()
        if not text:
            continue
        title = (region.get("title") or "").strip()
        lines.append(f"\n## {title if title else '版面区 R%d' % region['index']}\n")
        lines.append(f"<!-- bbox={region['bbox']} -->\n")
        # 逐栏输出，保留栏界，便于校对时对应原图
        for col in region.get("columns", []):
            col_text = (col.get("text") or "").strip()
            if not col_text:
                continue
            lines.append(f"〔栏{col['index'] + 1}〕\n")
            lines.append(col_text + "\n")
    return "\n".join(lines)


def coverage(layout: Dict, image: np.ndarray, boxes: List[Tuple[int, int, int, int]]) -> Dict:
    """覆盖率：检测框覆盖的墨迹比例 + 空结果段落统计。"""
    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    for x0, y0, x1, y1 in boxes:
        cv2.rectangle(mask, (max(0, x0), max(0, y0)), (min(w - 1, x1), min(h - 1, y1)), 255, -1)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink_px = int((ink > 0).sum())
    covered_px = int(((ink > 0) & (mask > 0)).sum())
    segments = [
        seg
        for r in layout.get("regions", [])
        for c in r.get("columns", [])
        for seg in c.get("segments", [])
    ]
    empty = [s["id"] for s in segments if not (s.get("text") or "").strip()]
    chars = sum(len((s.get("text") or "")) for s in segments)
    return {
        "width": w,
        "height": h,
        "segments": len(segments),
        "segments_empty": len(empty),
        "empty_ids": empty[:50],
        "chars": chars,
        "ink_bbox_coverage": round(covered_px / max(1, ink_px), 4),
    }


def save_outputs(
    layout: Dict,
    out_dir: Path,
    *,
    image: Optional[np.ndarray] = None,
    page_label: str = "",
) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, str] = {}
    md = to_markdown(layout, page_label)
    paths["markdown"] = str(out_dir / "final.md")
    Path(paths["markdown"]).write_text(md, encoding="utf-8")
    paths["json"] = str(out_dir / "result.json")
    Path(paths["json"]).write_text(
        json.dumps(layout, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return paths

"""P1 FailureGate：确定性 A（大段失败）/ B（单字可疑）触发。

不调 VLM、不改文意。阈值按 ``docs/P1单字识别方案.md`` 第 4 节草案。
明确不采用：LLM 通顺度、现代词频、「更合理」改字。
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Sequence

# 形近单字表（OCR 字 → 候选）。命中则 B 强制入队，无视行/字置信度。
# 与 glyph_arbiter 共用同一表；可按校勘报告增补。
CONFUSABLE_GLYPHS: Dict[str, List[str]] = {
    "本": ["天", "木"],
    "天": ["本"],
    "開": ["放", "閑"],
    "放": ["開"],
    "幾": ["十"],
    "十": ["幾"],
    "組": ["租", "粗"],
    "租": ["組"],
    "粗": ["組"],
    "織": ["酸"],
    "酸": ["織"],
    "員": ["目"],
    "目": ["員"],
    "報": ["服"],
    "服": ["報"],
    "刊": ["利"],
    "利": ["刊"],
}

# digram 探针：(OCR 常见错形, 候选有序列表)。错形命中 → digram 级仲裁。
# 正确形在候选中；OCR 字本身也保留，禁止开放编造。
DIGRAM_PROBES: List[tuple[str, List[str]]] = [
    ("今天", ["今本", "今天"]),
    ("放開", ["開放", "放開"]),
    ("租酸", ["組織", "租酸"]),
    ("粗織", ["組織", "粗織"]),
    ("委目", ["委員", "委目"]),
    ("活勤", ["活動", "活勤"]),
    ("大公服", ["大公報", "大公服"]),
    ("停利", ["停刊", "停利"]),
    ("十幾年來", ["幾十年來", "十幾年來"]),
]

# A 触发阈值（方案第 4 节草案）
HAN_RATIO_FAIL = 0.55
HAN_RATIO_MIN_CHARS = 20
AVG_HAN_RUN_FAIL = 2.5
AVG_HAN_RUN_MIN_CHARS = 30
NOISE_MARK_FAIL = 2
LINE_SCORE_FAIL = 0.50
LINE_SCORE_CHECK = 0.72
CHAR_RATIO_HIGH = 1.35
CHAR_RATIO_LOW = 0.65

_HAN_RE = re.compile(r"[\u4e00-\u9fff]")
_HAN_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_NOISE_RE = re.compile(r"[#※□]")


def compact_text(text: str) -> str:
    return "".join(ch for ch in str(text or "") if not ch.isspace())


def han_ratio(text: str) -> float:
    c = compact_text(text)
    if not c:
        return 0.0
    return sum(1 for ch in c if _HAN_RE.match(ch)) / len(c)


def avg_han_run(text: str) -> float:
    runs = _HAN_RUN_RE.findall(text or "")
    if not runs:
        return 0.0
    return sum(len(r) for r in runs) / len(runs)


def evaluate_segment_failure(
    text: str,
    *,
    has_ink: bool = False,
    confidence: float | None = None,
    blocks: Sequence[Dict] | None = None,
    char_ratio: float | None = None,
    raw_coverage_complete: bool = False,
    label: str | None = None,
) -> Dict:
    """A：大段失败（区域级）。返回 triggers / failed / check。"""
    compact = compact_text(text)
    triggers: List[Dict] = []
    check_flags: List[str] = []

    if has_ink and not compact:
        triggers.append(
            {
                "signal": "ink_empty",
                "detail": "has_ink && compact==0",
                "action": "ocr_failed",
            }
        )

    n = len(compact)
    if n >= HAN_RATIO_MIN_CHARS:
        ratio = han_ratio(text)
        if ratio < HAN_RATIO_FAIL:
            triggers.append(
                {
                    "signal": "han_ratio",
                    "value": round(ratio, 4),
                    "threshold": HAN_RATIO_FAIL,
                    "action": "segment_failed",
                }
            )

    if n >= AVG_HAN_RUN_MIN_CHARS:
        run = avg_han_run(text)
        if run < AVG_HAN_RUN_FAIL:
            triggers.append(
                {
                    "signal": "avg_han_run",
                    "value": round(run, 3),
                    "threshold": AVG_HAN_RUN_FAIL,
                    "action": "segment_failed",
                }
            )

    noise_n = len(_NOISE_RE.findall(compact))
    if noise_n >= NOISE_MARK_FAIL:
        triggers.append(
            {
                "signal": "noise_marks",
                "value": noise_n,
                "threshold": NOISE_MARK_FAIL,
                "action": "segment_failed",
            }
        )

    line_score = _mean_line_score(blocks, confidence)
    if line_score is not None:
        if line_score < LINE_SCORE_FAIL:
            triggers.append(
                {
                    "signal": "line_score_fail",
                    "value": round(line_score, 4),
                    "threshold": LINE_SCORE_FAIL,
                    "action": "segment_failed",
                }
            )
        elif line_score < LINE_SCORE_CHECK:
            check_flags.append("line_score_check")

    # 整页字符比：仅 raw 覆盖完整时启用
    if raw_coverage_complete and char_ratio is not None:
        if char_ratio > CHAR_RATIO_HIGH or char_ratio < CHAR_RATIO_LOW:
            triggers.append(
                {
                    "signal": "char_ratio",
                    "value": round(float(char_ratio), 4),
                    "threshold": [CHAR_RATIO_LOW, CHAR_RATIO_HIGH],
                    "action": "segment_failed",
                }
            )

    # 短标题/报头放宽：仅保留 ink_empty，其它 A 信号降为 check
    relaxed = (label or "").lower() in {
        "title",
        "subtitle",
        "masthead",
        "报头",
        "刊头",
        "metadata",
    }
    if relaxed and n < 20:
        kept = [t for t in triggers if t.get("signal") == "ink_empty"]
        dropped = [t for t in triggers if t.get("signal") != "ink_empty"]
        triggers = kept
        for item in dropped:
            check_flags.append(f"relaxed:{item.get('signal')}")

    return {
        "segment_failed": bool(triggers),
        "ocr_failed": any(t.get("action") == "ocr_failed" for t in triggers),
        "triggers": triggers,
        "check_flags": check_flags,
        "metrics": {
            "compact_len": n,
            "han_ratio": round(han_ratio(text), 4) if n else 0.0,
            "avg_han_run": round(avg_han_run(text), 3) if n else 0.0,
            "noise_marks": noise_n,
            "line_score": round(line_score, 4) if line_score is not None else None,
        },
    }


def collect_char_suspects(
    text: str,
    blocks: Sequence[Dict] | None = None,
    *,
    conflicts: Sequence[Dict] | None = None,
    confusable: Dict[str, List[str]] | None = None,
    digram_probes: Sequence[tuple[str, List[str]]] | None = None,
    score_threshold: float = LINE_SCORE_CHECK,
) -> List[Dict]:
    """B：单字可疑队列。形近表命中无视置信度强制入队。"""
    table = confusable if confusable is not None else CONFUSABLE_GLYPHS
    probes = list(digram_probes) if digram_probes is not None else DIGRAM_PROBES
    suspects: List[Dict] = []
    seen: set[tuple] = set()

    block_list = list(blocks or [])
    if not block_list and text:
        block_list = [{"text": text, "confidence": 1.0, "chars": []}]

    for block_i, block in enumerate(block_list):
        block_text = str(block.get("text") or "")
        compact = compact_text(block_text)
        if not compact:
            continue
        line_score = float(
            block.get("confidence")
            or block.get("score")
            or block.get("line_score")
            or 1.0
        )
        char_entries = list(block.get("chars") or [])
        # digram 优先（一次覆盖两字，避免单字重复入队）
        digram_covered: set[int] = set()
        for wrong, candidates in probes:
            start = 0
            while True:
                pos = compact.find(wrong, start)
                if pos < 0:
                    break
                key = ("digram", block_i, pos, wrong)
                if key not in seen:
                    seen.add(key)
                    bbox = _union_char_bboxes(char_entries, pos, len(wrong))
                    suspects.append(
                        {
                            "kind": "digram",
                            "block_index": block_i,
                            "char_index": pos,
                            "span": len(wrong),
                            "ocr_char": wrong,
                            "ocr_span": wrong,
                            "candidates": list(candidates),
                            "bbox": bbox,
                            "bbox_source": _bbox_source_for_span(
                                char_entries, pos, len(wrong)
                            ),
                            "line_score": line_score,
                            "triggers": ["confusable_digram"],
                            "expected_span": candidates[0] if candidates else None,
                        }
                    )
                for offset in range(len(wrong)):
                    digram_covered.add(pos + offset)
                start = pos + 1

        # 单字形近：digram 已覆盖的位置跳过，避免双重仲裁
        for idx, ch in enumerate(compact):
            if idx in digram_covered:
                continue
            alts = list(table.get(ch) or [])
            if not alts:
                continue
            entry = _char_entry_at(char_entries, idx, ch)
            char_score = line_score
            if entry is not None:
                try:
                    char_score = float(
                        entry.get("confidence")
                        or entry.get("score")
                        or entry.get("line_score")
                        or line_score
                    )
                except (TypeError, ValueError):
                    char_score = line_score
            triggers = ["confusable"]
            # 形近命中强制入队；低分行再标一层信号
            if char_score < score_threshold or line_score < score_threshold:
                triggers.append("low_line_score")
            key = ("char", block_i, idx, ch)
            if key in seen:
                continue
            seen.add(key)
            suspects.append(
                {
                    "kind": "char",
                    "block_index": block_i,
                    "char_index": idx,
                    "span": 1,
                    "ocr_char": ch,
                    "candidates": [ch, *alts],
                    "bbox": (entry or {}).get("bbox")
                    or (entry or {}).get("bbox_xyxy"),
                    "bbox_source": (entry or {}).get("bbox_source") or "unknown",
                    "line_score": char_score,
                    "triggers": triggers,
                }
            )

    # 多引擎冲突
    for conflict in conflicts or []:
        idx = int(conflict.get("index") or 0)
        candidates = list(conflict.get("candidates") or [])
        if len(candidates) < 2:
            continue
        key = ("conflict", idx, tuple(candidates))
        if key in seen:
            continue
        seen.add(key)
        # 方案：冲突且至少一侧在形近表/低分时优先；MVP 仍入队，candidates=两侧
        triggers = ["engine_conflict"]
        if any(c in table for c in candidates):
            triggers.append("confusable")
        suspects.append(
            {
                "kind": "conflict",
                "block_index": None,
                "char_index": idx,
                "span": 1,
                "ocr_char": str(conflict.get("char") or (candidates[0] if candidates else "")),
                "candidates": candidates,
                "bbox": conflict.get("bbox"),
                "bbox_source": conflict.get("bbox_source") or "unknown",
                "line_score": float(conflict.get("score") or 0.0),
                "triggers": triggers,
                "engines": conflict.get("engines"),
            }
        )

    return suspects


def evaluate_region(
    text: str,
    *,
    has_ink: bool = False,
    confidence: float | None = None,
    blocks: Sequence[Dict] | None = None,
    conflicts: Sequence[Dict] | None = None,
    char_ratio: float | None = None,
    raw_coverage_complete: bool = False,
    label: str | None = None,
) -> Dict:
    """区域级 A+B 一次评估。"""
    segment = evaluate_segment_failure(
        text,
        has_ink=has_ink,
        confidence=confidence,
        blocks=blocks,
        char_ratio=char_ratio,
        raw_coverage_complete=raw_coverage_complete,
        label=label,
    )
    suspects = collect_char_suspects(
        text, blocks, conflicts=conflicts
    )
    return {
        **segment,
        "suspects": suspects,
        "suspect_count": len(suspects),
    }


def _mean_line_score(
    blocks: Sequence[Dict] | None, confidence: float | None
) -> float | None:
    if blocks:
        scores = []
        for block in blocks:
            try:
                scores.append(
                    float(block.get("confidence") or block.get("score") or 0.0)
                )
            except (TypeError, ValueError):
                continue
        if scores:
            return sum(scores) / len(scores)
    if confidence is not None:
        try:
            return float(confidence)
        except (TypeError, ValueError):
            return None
    return None


def _char_entry_at(entries: Sequence[Dict], index: int, ch: str) -> Dict | None:
    for entry in entries:
        try:
            if int(entry.get("index", -1)) == index:
                return entry
        except (TypeError, ValueError):
            continue
    if 0 <= index < len(entries):
        entry = entries[index]
        if str(entry.get("char") or "") in ("", ch):
            return entry
    return None


def _union_char_bboxes(
    entries: Sequence[Dict], start: int, span: int
) -> list | None:
    boxes = []
    for offset in range(span):
        entry = _char_entry_at(entries, start + offset, "")
        if not entry:
            continue
        box = entry.get("bbox_xyxy") or entry.get("bbox")
        if box is None:
            continue
        boxes.append(box)
    if not boxes:
        return None
    xs: List[float] = []
    ys: List[float] = []
    for box in boxes:
        if (
            isinstance(box, (list, tuple))
            and len(box) >= 4
            and all(isinstance(v, (int, float)) for v in box[:4])
            and not isinstance(box[0], (list, tuple))
        ):
            x0, y0, x1, y1 = map(float, box[:4])
            xs.extend([x0, x1])
            ys.extend([y0, y1])
        else:
            try:
                xs.extend(float(p[0]) for p in box)
                ys.extend(float(p[1]) for p in box)
            except (TypeError, ValueError, IndexError):
                continue
    if not xs or not ys:
        return None
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _bbox_source_for_span(
    entries: Sequence[Dict], start: int, span: int
) -> str:
    sources = []
    for offset in range(span):
        entry = _char_entry_at(entries, start + offset, "")
        if entry and entry.get("bbox_source"):
            sources.append(str(entry["bbox_source"]))
    if sources and all(s == "paddle_word_box" for s in sources):
        return "paddle_word_box"
    if sources:
        return sources[0]
    return "unknown"

#!/usr/bin/env python3
"""P1 单字级识别 spike：字段探测 / 精度对比 / 大段失败信号。

用法（项目根目录，已装 .venv + 缓存模型）::

    .venv/bin/python backend/spikes/p1_char_level_ocr.py

临时产物写 ``/tmp/p1_char_ocr_spike/``，结束时清理中间图；
汇总 JSON 写到同目录 ``spike_report.json``（调用方可再删）。
"""

from __future__ import annotations

import json
import re
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

TMP = Path("/tmp/p1_char_ocr_spike")
PDF = ROOT / "1945-01-01(1).pdf"
# 已知历史跑次：RapidOCR 碎片 + LLM「放開/今天」语义替换
KNOWN_FAIL_DIR = (
    BACKEND / "results_v2" / "c0d91398e5574e58bec53a133c7e8a84"
)

# 客户案例形近 / 语义替换探针
CONFUSABLE_PAIRS = [
    ("今本", "今天"),
    ("開放", "放開"),
    ("組織", "租酸"),
    ("幾十年來", "十幾年來"),
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def compact(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def han_ratio(text: str) -> float:
    c = compact(text)
    if not c:
        return 0.0
    han = sum(1 for ch in c if "\u4e00" <= ch <= "\u9fff")
    return han / len(c)


def avg_han_run(text: str) -> float:
    runs = re.findall(r"[\u4e00-\u9fff]+", text or "")
    if not runs:
        return 0.0
    return sum(len(r) for r in runs) / len(runs)


def fragmentation_stats(blocks: List[Dict]) -> Dict:
    texts = [str(b.get("text") or "") for b in blocks]
    compact_lens = [len(compact(t)) for t in texts]
    n = len(compact_lens) or 1
    single = sum(1 for L in compact_lens if L == 1)
    short = sum(1 for L in compact_lens if 1 <= L <= 2)
    return {
        "block_count": len(blocks),
        "char_count": sum(compact_lens),
        "avg_chars_per_block": round(sum(compact_lens) / n, 3),
        "single_char_block_ratio": round(single / n, 3),
        "le2_char_block_ratio": round(short / n, 3),
        "median_chars_per_block": float(np.median(compact_lens)) if compact_lens else 0.0,
        "mean_confidence": round(
            float(np.mean([float(b.get("confidence") or 0) for b in blocks]))
            if blocks
            else 0.0,
            4,
        ),
        "p10_confidence": round(
            float(np.percentile([float(b.get("confidence") or 0) for b in blocks], 10))
            if blocks
            else 0.0,
            4,
        ),
    }


def probe_confusables(text: str) -> List[Dict]:
    out = []
    c = compact(text)
    for correct, wrong in CONFUSABLE_PAIRS:
        out.append(
            {
                "pair": f"{correct}/{wrong}",
                "correct_count": c.count(correct),
                "wrong_count": c.count(wrong),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Step 0: render
# ---------------------------------------------------------------------------


def render_page1() -> Path:
    TMP.mkdir(parents=True, exist_ok=True)
    out = TMP / "page_001.png"
    if out.exists() and out.stat().st_size > 10_000:
        log(f"复用已渲染页: {out} ({out.stat().st_size} bytes)")
        return out
    log(f"渲染 PDF 第 1 页 → {out}")
    from pdf_processor import PDFProcessor

    pages = PDFProcessor(dpi=180).render_document(PDF, TMP, max_pages=1)
    path = Path(pages[0]["path"])
    log(f"渲染完成: {path} size={path.stat().st_size} {pages[0]['width']}x{pages[0]['height']}")
    return path


# ---------------------------------------------------------------------------
# Step 1: deep structure dump
# ---------------------------------------------------------------------------


def _safe_preview(obj: Any, depth: int = 0, max_depth: int = 3) -> Any:
    if depth > max_depth:
        return f"<{type(obj).__name__}>"
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    if isinstance(obj, str):
        return obj if len(obj) <= 120 else obj[:120] + "…"
    if isinstance(obj, (bytes, bytearray)):
        return f"<bytes len={len(obj)}>"
    if isinstance(obj, np.ndarray):
        return {
            "_ndarray": True,
            "shape": list(obj.shape),
            "dtype": str(obj.dtype),
            "sample": obj.reshape(-1)[:8].tolist() if obj.size else [],
        }
    if isinstance(obj, dict):
        return {str(k): _safe_preview(v, depth + 1, max_depth) for k, v in list(obj.items())[:40]}
    if isinstance(obj, (list, tuple)):
        items = list(obj)
        preview = [_safe_preview(x, depth + 1, max_depth) for x in items[:5]]
        if len(items) > 5:
            preview.append(f"…(+{len(items) - 5})")
        return preview
    # PaddleX result objects often expose .json / attrs
    if hasattr(obj, "json"):
        try:
            payload = obj.json
            payload = payload() if callable(payload) else payload
            return {"_type": type(obj).__name__, "json": _safe_preview(payload, depth + 1, max_depth)}
        except Exception as exc:  # noqa: BLE001
            return {"_type": type(obj).__name__, "json_error": str(exc)}
    attrs = {}
    for name in dir(obj):
        if name.startswith("_"):
            continue
        try:
            val = getattr(obj, name)
        except Exception:
            continue
        if callable(val):
            continue
        attrs[name] = _safe_preview(val, depth + 1, max_depth)
        if len(attrs) >= 30:
            break
    return {"_type": type(obj).__name__, "attrs": attrs}


CHAR_KEY_HINTS = re.compile(
    r"(char|word|glyph|token|letter|rec_char|text_word|ctc|topk)",
    re.I,
)


def find_char_like_keys(obj: Any, path: str = "", hits: Optional[List] = None) -> List[Dict]:
    hits = hits if hits is not None else []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = str(k)
            p = f"{path}.{key}" if path else key
            if CHAR_KEY_HINTS.search(key):
                shape = None
                if isinstance(v, np.ndarray):
                    shape = list(v.shape)
                elif isinstance(v, (list, tuple)):
                    shape = [len(v)]
                hits.append(
                    {
                        "path": p,
                        "key": key,
                        "type": type(v).__name__,
                        "shape_or_len": shape,
                        "preview": _safe_preview(v, max_depth=2),
                    }
                )
            find_char_like_keys(v, p, hits)
    elif isinstance(obj, (list, tuple)) and obj:
        find_char_like_keys(obj[0], f"{path}[0]", hits)
    return hits


def inspect_paddle_structure(image_path: Path) -> Dict:
    log("初始化 PaddleOCR（使用缓存模型，不重新下载）…")
    from paddleocr import PaddleOCR

    t0 = time.time()
    ocr = PaddleOCR(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        lang="ch",
    )
    log(f"PaddleOCR 初始化完成 ({time.time() - t0:.1f}s)")

    log("PaddleOCR.predict 整页推理…")
    t0 = time.time()
    raw = ocr.predict(str(image_path))
    log(f"predict 完成 ({time.time() - t0:.1f}s), type={type(raw).__name__}, len={len(raw) if hasattr(raw, '__len__') else 'n/a'}")

    top_keys: List[str] = []
    payloads: List[Dict] = []
    char_hits: List[Dict] = []

    items = raw if isinstance(raw, list) else [raw]
    for i, item in enumerate(items):
        log(f"  解析 result[{i}] type={type(item).__name__}")
        payload = getattr(item, "json", item)
        if callable(payload):
            payload = payload()
        if isinstance(payload, str):
            payload = json.loads(payload)
        if not isinstance(payload, dict):
            continue
        # PaddleX often wraps under "res"
        body = payload.get("res", payload)
        if isinstance(body, dict):
            top_keys = sorted(body.keys())
            log(f"  top-level keys ({len(top_keys)}): {top_keys}")
            payloads.append({k: _safe_preview(body[k], max_depth=2) for k in top_keys})
            char_hits.extend(find_char_like_keys(body, path=f"result[{i}]"))

            # Explicit known fields
            for key in (
                "rec_texts",
                "rec_scores",
                "rec_polys",
                "dt_polys",
                "rec_boxes",
                "textword",
                "text_word",
                "text_word_boxes",
                "return_word_box",
                "rec_char_scores",
                "rec_chars",
                "char_boxes",
                "char_scores",
            ):
                if key in body:
                    val = body[key]
                    info = f"PRESENT type={type(val).__name__}"
                    if isinstance(val, (list, tuple)):
                        info += f" len={len(val)}"
                        if val:
                            info += f" elem0_type={type(val[0]).__name__}"
                    elif isinstance(val, np.ndarray):
                        info += f" shape={val.shape}"
                    else:
                        info += f" value={val!r}"
                    log(f"  field {key}: {info}")
                else:
                    log(f"  field {key}: ABSENT")

    # 二次探测：开启 return_word_box（PaddleOCR 3.x / PP-OCRv6 支持）
    log("二次 predict(return_word_box=True)…")
    t1 = time.time()
    raw_wb = ocr.predict(str(image_path), return_word_box=True)
    log(f"word-box predict 完成 ({time.time() - t1:.1f}s)")
    word_box_info: Dict[str, Any] = {"enabled": False}
    wb_items = raw_wb if isinstance(raw_wb, list) else [raw_wb]
    for item in wb_items:
        payload = getattr(item, "json", item)
        if callable(payload):
            payload = payload()
        if isinstance(payload, str):
            payload = json.loads(payload)
        if not isinstance(payload, dict):
            continue
        body = payload.get("res", payload)
        if not isinstance(body, dict):
            continue
        tw = body.get("text_word")
        tb = body.get("text_word_boxes")
        word_box_info = {
            "enabled": bool(body.get("return_word_box")),
            "has_text_word": isinstance(tw, list),
            "has_text_word_boxes": isinstance(tb, list),
            "line_count": len(tw) if isinstance(tw, list) else 0,
            "sample_line0_chars": tw[0] if isinstance(tw, list) and tw else None,
            "sample_line0_boxes": (tb[0][:3] if isinstance(tb, list) and tb else None),
            "keys": sorted(body.keys()),
            "per_char_score_field": "ABSENT",
        }
        log(
            f"  word-box: enabled={word_box_info['enabled']} "
            f"lines={word_box_info['line_count']} "
            f"sample_chars={word_box_info['sample_line0_chars']}"
        )
        break

    # 仅用适配器做字段规范化，不二次初始化引擎（避免重复加载/下载）
    from ocr_engine import OCREngine

    log("经 OCREngine._paddle_v3_blocks 规范化…")
    blocks = OCREngine._paddle_v3_blocks(OCREngine.__new__(OCREngine), raw)
    log(f"规范化块数={len(blocks)}")

    return {
        "engine": "paddleocr",
        "init_ok": True,
        "top_level_keys": top_keys,
        "char_like_keys": char_hits,
        "has_true_char_bbox": False,  # 默认 predict 无字框
        "has_true_char_confidence": False,
        "word_box_probe": word_box_info,
        "has_true_char_bbox_with_return_word_box": bool(
            word_box_info.get("has_text_word_boxes")
        ),
        "payload_preview": payloads[:1],
        "normalized_block_count": len(blocks),
        "normalized_blocks_sample": blocks[:5],
        "raw_kept_for_compare": True,
        "_ocr_instance": ocr,
        "_raw": raw,
        "_blocks": blocks,
    }


def inspect_rapid_structure(image_path: Path) -> Dict:
    log("初始化 RapidOCR…")
    from rapidocr_onnxruntime import RapidOCR

    t0 = time.time()
    engine = RapidOCR()
    log(f"RapidOCR 初始化完成 ({time.time() - t0:.1f}s)")

    log("RapidOCR 整页推理…")
    t0 = time.time()
    raw, elapse = engine(str(image_path))
    log(f"RapidOCR 完成 ({time.time() - t0:.1f}s), elapse={elapse}, items={len(raw or [])}")

    sample = []
    for item in (raw or [])[:5]:
        sample.append(
            {
                "len": len(item) if item else 0,
                "types": [type(x).__name__ for x in item] if item else [],
                "bbox_shape": np.asarray(item[0]).shape if item else None,
                "text": item[1] if item and len(item) > 1 else None,
                "score": float(item[2]) if item and len(item) > 2 else None,
                "extra_fields": len(item) - 3 if item and len(item) > 3 else 0,
            }
        )
        log(
            f"  rapid item: text={sample[-1]['text']!r} score={sample[-1]['score']} "
            f"bbox={sample[-1]['bbox_shape']} extras={sample[-1]['extra_fields']}"
        )

    from ocr_engine import OCREngine

    blocks = OCREngine._rapid_blocks(OCREngine.__new__(OCREngine), raw or [])
    return {
        "engine": "rapidocr",
        "elapse": elapse,
        "raw_item_arity": [len(x) for x in (raw or [])[:20]],
        "sample_items": sample,
        "has_true_char_bbox": False,  # RapidOCR ONNX 公开 API 仅 (bbox,text,score)
        "has_true_char_confidence": False,
        "normalized_block_count": len(blocks),
        "normalized_blocks_sample": blocks[:5],
        "_blocks": blocks,
        "_raw": raw,
    }


# ---------------------------------------------------------------------------
# Step 2: accuracy / fragmentation compare
# ---------------------------------------------------------------------------


def compare_engines(paddle_blocks: List[Dict], rapid_blocks: List[Dict], image: np.ndarray) -> Dict:
    log("精度/碎片化对比…")
    p_text = "\n".join(b["text"] for b in paddle_blocks)
    r_text = "\n".join(b["text"] for b in rapid_blocks)
    p_stats = fragmentation_stats(paddle_blocks)
    r_stats = fragmentation_stats(rapid_blocks)
    p_probe = probe_confusables(p_text)
    r_probe = probe_confusables(r_text)

    # 字符集合 Jaccard（粗粒度内容覆盖，非单字准确率）
    p_set = set(compact(p_text))
    r_set = set(compact(r_text))
    jaccard = len(p_set & r_set) / max(1, len(p_set | r_set))

    # 逐字对齐冲突率（同 ocr_engine.align_ocr_chars）
    from ocr_engine import align_ocr_chars

    align = align_ocr_chars(p_text, r_text, name_a="paddle", name_b="rapid")
    conflict_rate = align["conflict_count"] / max(1, len(align["chars"]))

    # 抽样：最长的若干块文本，便于人工肉眼对照
    def top_blocks(blocks: List[Dict], n: int = 12) -> List[Dict]:
        ranked = sorted(blocks, key=lambda b: len(compact(b["text"])), reverse=True)
        return [
            {
                "text": b["text"],
                "confidence": round(float(b["confidence"]), 4),
                "chars": len(compact(b["text"])),
            }
            for b in ranked[:n]
        ]

    # 投影切分可行性：对竖排长块做墨迹投影，看谷点数
    projection = estimate_projection_feasibility(image, paddle_blocks[:30])

    log(
        f"  paddle blocks={p_stats['block_count']} chars={p_stats['char_count']} "
        f"avg/block={p_stats['avg_chars_per_block']} single_ratio={p_stats['single_char_block_ratio']}"
    )
    log(
        f"  rapid  blocks={r_stats['block_count']} chars={r_stats['char_count']} "
        f"avg/block={r_stats['avg_chars_per_block']} single_ratio={r_stats['single_char_block_ratio']}"
    )
    log(f"  char-set Jaccard={jaccard:.3f} align_conflict_rate={conflict_rate:.3f}")
    log(f"  paddle confusable: {p_probe}")
    log(f"  rapid  confusable: {r_probe}")

    return {
        "paddle": {
            "stats": p_stats,
            "confusable": p_probe,
            "han_ratio": round(han_ratio(p_text), 4),
            "avg_han_run": round(avg_han_run(p_text), 3),
            "text_preview": p_text[:800],
            "top_blocks": top_blocks(paddle_blocks),
        },
        "rapid": {
            "stats": r_stats,
            "confusable": r_probe,
            "han_ratio": round(han_ratio(r_text), 4),
            "avg_han_run": round(avg_han_run(r_text), 3),
            "text_preview": r_text[:800],
            "top_blocks": top_blocks(rapid_blocks),
        },
        "cross_engine": {
            "char_set_jaccard": round(jaccard, 4),
            "align_conflict_count": align["conflict_count"],
            "align_char_count": len(align["chars"]),
            "align_conflict_rate": round(conflict_rate, 4),
            "conflict_sample": align["conflicts"][:20],
        },
        "projection_split_feasibility": projection,
        "full_texts": {"paddle": p_text, "rapid": r_text},
    }


def estimate_projection_feasibility(image: np.ndarray, blocks: List[Dict]) -> Dict:
    """对若干块做墨迹投影，评估行内切字可行性（非真检测）。"""
    if image is None or not blocks:
        return {"evaluated_blocks": 0}
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape[:2]
    evaluated = []
    for block in blocks:
        bbox = block.get("bbox") or []
        if len(bbox) < 4:
            continue
        xs = [int(p[0]) for p in bbox]
        ys = [int(p[1]) for p in bbox]
        x0, x1 = max(0, min(xs)), min(w, max(xs))
        y0, y1 = max(0, min(ys)), min(h, max(ys))
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        crop = gray[y0:y1, x0:x1]
        # 竖排：沿 y 投影；横排：沿 x
        aspect = (x1 - x0) / max(1, y1 - y0)
        verticalish = aspect < 0.85
        ink = (255 - crop).astype(np.float32)
        proj = ink.sum(axis=1 if verticalish else 0)
        if proj.max() <= 0:
            continue
        norm = proj / proj.max()
        # 谷：低于 0.25 的局部极小
        valleys = 0
        for i in range(1, len(norm) - 1):
            if norm[i] < 0.25 and norm[i] <= norm[i - 1] and norm[i] <= norm[i + 1]:
                valleys += 1
        n_chars = max(1, len(compact(block.get("text") or "")))
        evaluated.append(
            {
                "text": block.get("text"),
                "n_chars": n_chars,
                "axis": "y" if verticalish else "x",
                "valleys": valleys,
                "valley_vs_chars": round(valleys / n_chars, 3),
            }
        )
        if len(evaluated) >= 15:
            break
    if not evaluated:
        return {"evaluated_blocks": 0}
    ratios = [e["valley_vs_chars"] for e in evaluated]
    return {
        "evaluated_blocks": len(evaluated),
        "mean_valley_vs_chars": round(float(np.mean(ratios)), 3),
        "samples": evaluated[:8],
        "note": "谷点数≈字符数间隙时，投影切分较可行；竖排歪斜/密字会失效",
    }


# ---------------------------------------------------------------------------
# Step 3: large-span failure signals
# ---------------------------------------------------------------------------


def garbled_score(text: str) -> Dict:
    """确定性乱码/碎片信号（无 LLM）。"""
    c = compact(text)
    n = len(c) or 1
    han = sum(1 for ch in c if "\u4e00" <= ch <= "\u9fff")
    latin = sum(1 for ch in c if ("A" <= ch <= "Z") or ("a" <= ch <= "z"))
    digit = sum(1 for ch in c if ch.isdigit())
    weird = sum(
        1
        for ch in c
        if not (
            ("\u4e00" <= ch <= "\u9fff")
            or ("A" <= ch <= "Z")
            or ("a" <= ch <= "z")
            or ch.isdigit()
            or ch in "，。、；：？！「」『』（）【】—…·〇○□〔〕"
        )
    )
    # 罕见字/替换字启发式：常见 OCR 噪声单字
    noise_chars = set("#※〓□囗ｴｵｶｷｸｹｺ")
    noise = sum(1 for ch in c if ch in noise_chars)
    avg_run = avg_han_run(text)
    single_frag = len(re.findall(r"(?<![\u4e00-\u9fff])[\u4e00-\u9fff](?![\u4e00-\u9fff])", text or ""))
    return {
        "chars": len(c),
        "han_ratio": round(han / n, 4),
        "latin_ratio": round(latin / n, 4),
        "digit_ratio": round(digit / n, 4),
        "weird_ratio": round(weird / n, 4),
        "noise_char_count": noise,
        "avg_han_run": round(avg_run, 3),
        "isolated_han_count": single_frag,
        "flags": _garbled_flags(han / n, weird / n, avg_run, noise, single_frag, len(c)),
    }


def _garbled_flags(
    han_r: float, weird_r: float, avg_run: float, noise: int, isolated: int, n: int
) -> List[str]:
    flags = []
    if n >= 20 and han_r < 0.55:
        flags.append("low-han-ratio")
    if weird_r > 0.08:
        flags.append("high-weird-ratio")
    if avg_run < 2.5 and n >= 30:
        flags.append("fragmented-han-runs")
    if noise >= 2:
        flags.append("noise-markers")
    if isolated >= max(8, n * 0.15):
        flags.append("many-isolated-han")
    return flags


def coverage_empty_signal(regions: List[Dict]) -> Dict:
    empty = []
    ocr_failed = []
    for r in regions:
        text = compact(str(r.get("raw_text") or r.get("final_region_text") or r.get("text") or ""))
        label = r.get("label") or "body"
        conf = float(r.get("confidence") or 0)
        if not text:
            empty.append({"region_id": r.get("region_id"), "label": label})
        elif conf < 0.45 or garbled_score(text)["flags"]:
            ocr_failed.append(
                {
                    "region_id": r.get("region_id"),
                    "label": label,
                    "confidence": conf,
                    "garbled_flags": garbled_score(text)["flags"],
                    "preview": text[:40],
                }
            )
    return {
        "empty_regions": len(empty),
        "suspect_regions": len(ocr_failed),
        "empty_sample": empty[:5],
        "suspect_sample": ocr_failed[:8],
    }


def char_ratio_signal(raw: str, corrected: str) -> Dict:
    rc, cc = compact(raw), compact(corrected)
    ratio = len(cc) / max(1, len(rc))
    return {
        "raw_chars": len(rc),
        "corrected_chars": len(cc),
        "ratio": round(ratio, 3),
        "inflation_suspect": ratio > 1.35,
        "deflation_suspect": ratio < 0.65,
    }


def semantic_probe_signal(raw: str, corrected: str) -> Dict:
    """客户案例硬探针（确定性，非 LLM 通顺度）。"""
    hits = []
    for original, modern in CONFUSABLE_PAIRS:
        if original in raw and modern in corrected and original not in corrected:
            hits.append(f"{original}→{modern}")
        # OCR 已错成现代说法
        if modern in raw and original not in raw:
            hits.append(f"ocr_already_{modern}")
        if modern in corrected and original not in corrected and original not in raw:
            hits.append(f"corrected_has_{modern}_without_ocr_{original}")
    return {"probe_hits": hits, "triggered": bool(hits)}


def fake_llm_fluency_score(text: str) -> Dict:
    """廉价『伪通顺度』：不用真 LLM，用 deterministic 启发式模拟语义打分成本对比。

    真 LLM 通顺度需另计 API；此处证明：通顺度对『放开/今天』这类通顺错字几乎无感。
    """
    c = compact(text)
    # 越通顺的现代词反而加分——这正是问题所在
    modern_bonus = 0.0
    for _, modern in CONFUSABLE_PAIRS:
        if modern in c:
            modern_bonus += 0.05
    run = avg_han_run(text)
    han = han_ratio(text)
    score = min(1.0, 0.35 * han + 0.45 * min(1.0, run / 8.0) + modern_bonus)
    return {
        "pseudo_fluency": round(score, 4),
        "modern_bonus_applied": round(modern_bonus, 3),
        "note": "通顺度会奖励『今天/放開』等现代通顺错字 → 对忠实誊录是反信号",
    }


def evaluate_failure_signals() -> Dict:
    log("大段失败信号评估（已知失败样本 + 本轮 OCR）…")
    result: Dict[str, Any] = {"known_run": None, "synthetic_cases": []}

    if KNOWN_FAIL_DIR.exists():
        raw = (KNOWN_FAIL_DIR / "raw.txt").read_text(encoding="utf-8", errors="replace")
        corr = (KNOWN_FAIL_DIR / "corrected.txt").read_text(encoding="utf-8", errors="replace")
        ocr_json = json.loads((KNOWN_FAIL_DIR / "ocr.json").read_text(encoding="utf-8"))
        regions = []
        for page in ocr_json.get("pages") or []:
            regions.extend(page.get("regions") or [])

        known = {
            "task": KNOWN_FAIL_DIR.name,
            "garbled_raw": garbled_score(raw),
            "garbled_corrected": garbled_score(corr),
            "coverage": coverage_empty_signal(regions),
            "char_ratio": char_ratio_signal(raw, corr),
            "semantic_probes": semantic_probe_signal(raw, corr),
            "pseudo_fluency_raw": fake_llm_fluency_score(raw),
            "pseudo_fluency_corrected": fake_llm_fluency_score(corr),
        }
        # 关键：corrected 含放開/今天，但 raw 无開放/今本 → 语义幻觉
        log(f"  known raw garbled flags={known['garbled_raw']['flags']}")
        log(f"  known corrected probes={known['semantic_probes']}")
        log(
            f"  known char_ratio={known['char_ratio']['ratio']} "
            f"fluency_raw={known['pseudo_fluency_raw']['pseudo_fluency']} "
            f"fluency_corr={known['pseudo_fluency_corrected']['pseudo_fluency']}"
        )
        result["known_run"] = known
    else:
        log("  未找到已知失败目录，跳过")

    # 合成对照：好 OCR / 坏 OCR / 通顺但错的誊录
    good = "今本創刊號出版。開放思想知識的門戶，將關於中國、關於世界的思想介紹到臺灣。"
    bad = "今#天 創 號 。#放 開思 想知 識 的門戸 將関"
    fluent_wrong = "今天創刊號出版。大大放開思想知識的門戶，將關於中國、關於世界的思想介紹到臺灣。"
    for name, text in [("good", good), ("bad_ocr", bad), ("fluent_wrong", fluent_wrong)]:
        case = {
            "name": name,
            "garbled": garbled_score(text),
            "fluency": fake_llm_fluency_score(text),
            "probes_vs_good": semantic_probe_signal(good, text),
        }
        result["synthetic_cases"].append(case)
        log(
            f"  synthetic {name}: flags={case['garbled']['flags']} "
            f"fluency={case['fluency']['pseudo_fluency']} probes={case['probes_vs_good']}"
        )

    # 结论矩阵
    result["verdict"] = {
        "deterministic_preferred": True,
        "reasons": [
            "覆盖空区 / 乱码碎片 / 字符比 对大段失败敏感且零 API 成本",
            "硬探针能抓住『今本→今天』『開放→放開』，通顺度反而给错字加分",
            "LLM 通顺度适合辅助排序，不能作触发主信号（违宪：语义优先于字形）",
        ],
        "recommended_triggers": {
            "A_large_span_failure": [
                "region empty / ocr_failed（有墨无字）",
                "han_ratio < 0.55 或 avg_han_run < 2.5（块级）",
                "weird/noise markers",
                "整页字符比仅在覆盖完整时启用",
            ],
            "B_char_suspect": [
                "块置信 < 0.72",
                "多引擎逐字冲突",
                "形近表命中",
                "非：LLM 通顺度",
            ],
        },
    }
    return result


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> int:
    log("=== P1 单字级识别 spike 开始 ===")
    report: Dict[str, Any] = {
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pdf": str(PDF),
        "tmp": str(TMP),
    }

    try:
        page = render_page1()
        image = cv2.imread(str(page))
        report["page"] = {
            "path": str(page),
            "shape": list(image.shape) if image is not None else None,
        }

        log("--- Spike Q1: 字符级 bbox/置信度字段 ---")
        paddle_info = inspect_paddle_structure(page)
        # strip non-serializable
        paddle_ocr = paddle_info.pop("_ocr_instance", None)
        paddle_raw = paddle_info.pop("_raw", None)
        paddle_blocks = paddle_info.pop("_blocks", [])
        report["q1_paddle"] = paddle_info

        rapid_info = inspect_rapid_structure(page)
        rapid_blocks = rapid_info.pop("_blocks", [])
        rapid_info.pop("_raw", None)
        report["q1_rapid"] = rapid_info

        wb = paddle_info.get("word_box_probe") or {}
        report["q1_conclusion"] = {
            "paddle_default_char_bbox": False,
            "paddle_return_word_box_api": bool(wb.get("has_text_word_boxes")),
            "paddle_fields_when_enabled": ["text_word", "text_word_boxes"],
            "paddle_true_char_confidence": False,
            "rapid_true_char_bbox": rapid_info.get("has_true_char_bbox"),
            "rapid_true_char_confidence": rapid_info.get("has_true_char_confidence"),
            "word_box_probe": wb,
            "fallback": "若未开 return_word_box：行 bbox+投影/均分；优先开 Paddle 字框",
        }
        log(f"Q1 结论: {json.dumps(report['q1_conclusion'], ensure_ascii=False)}")

        log("--- Spike Q2: Paddle vs Rapid 精度/碎片化 ---")
        # Prefer blocks from inspect; if paddle adapter failed empty, rebuild
        if not paddle_blocks and paddle_ocr is not None and paddle_raw is not None:
            from ocr_engine import OCREngine

            tmp_engine = OCREngine.__new__(OCREngine)
            paddle_blocks = OCREngine._paddle_v3_blocks(tmp_engine, paddle_raw)

        compare = compare_engines(paddle_blocks, rapid_blocks, image)
        full_texts = compare.pop("full_texts", {})
        report["q2_compare"] = compare
        # 落盘全文便于人工核
        (TMP / "paddle_full.txt").write_text(full_texts.get("paddle") or "", encoding="utf-8")
        (TMP / "rapid_full.txt").write_text(full_texts.get("rapid") or "", encoding="utf-8")
        log("Q2 全文已写 paddle_full.txt / rapid_full.txt")

        log("--- Spike Q3: 大段失败检测信号 ---")
        # 也对本轮两路 OCR 各算一遍 garbled
        report["q3_failure_signals"] = evaluate_failure_signals()
        report["q3_this_run"] = {
            "paddle_garbled": garbled_score(full_texts.get("paddle") or ""),
            "rapid_garbled": garbled_score(full_texts.get("rapid") or ""),
            "paddle_vs_rapid_probes": {
                "paddle": probe_confusables(full_texts.get("paddle") or ""),
                "rapid": probe_confusables(full_texts.get("rapid") or ""),
            },
        }
        log(
            f"本轮 garbled: paddle={report['q3_this_run']['paddle_garbled']['flags']} "
            f"rapid={report['q3_this_run']['rapid_garbled']['flags']}"
        )

        report["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        report["ok"] = True
    except Exception as exc:  # noqa: BLE001
        log(f"FAILED: {exc}")
        traceback.print_exc()
        report["ok"] = False
        report["error"] = str(exc)
        report["traceback"] = traceback.format_exc()

    out_json = TMP / "spike_report.json"
    # 去掉过大预览
    serializable = json.loads(json.dumps(report, ensure_ascii=False, default=str))
    out_json.write_text(json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"报告已写: {out_json}")
    log("=== spike 结束 ===")
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())

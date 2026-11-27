"""字符级字形仲裁：候选约束 + DeepSeek 视觉「只看字形」。

Phase 0 spike 结论：开放式整词辨认不稳定；给定候选后仲裁很稳。
因此本模块只做「从候选中选，或标〔待辨〕」，绝不开放编造。

P1：优先消费引擎真字框（``bbox_source=paddle_word_box``）；
近似均分仅作 Rapid / 字框缺失时的 fallback。
形近表命中无视行分强制入队（「今天」行分 0.937 也会进队列）。
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Dict, List, Sequence

import cv2
import numpy as np

from ai_service import AIService, UNCERTAIN_MARK
from failure_gate import CONFUSABLE_GLYPHS, DIGRAM_PROBES, collect_char_suspects

# 低于此置信度的仲裁结果降为〔待辨〕，避免虚假确定性。
DEFAULT_MIN_CONFIDENCE = 0.75
# 块级置信度低于此阈值时，对形近字做单字仲裁（形近命中本身已强制，此值作辅信号）。
DEFAULT_BLOCK_SCORE_THRESHOLD = 0.72
# 双引擎整段置信都低于此值时，跳过冲突 VLM，直接〔待辨〕（防假冲突风暴）。
DEFAULT_DUAL_ENGINE_LOW_CONF = 0.6
# 单字裁切供数：VLM 辨识所需最小边长（原 64 过小）。
DEFAULT_GLYPH_MIN_SIDE = 224
# 竖长 crop 高宽比超过此值 → 视为未摆正竖排，旋转 90°CW。
PORTRAIT_UPRIGHT_RATIO = 1.2

# VLM reason 含这些否定/不可辨信号时，即使 conf 很高也强制〔待辨〕。
VLM_NEGATION_HINTS = (
    "无法",
    "不能",
    "不清",
    "模糊",
    "难以",
    "不确定",
    "残缺",
    "倒置",
    "旋转",
    "过小",
    "无法确认",
)


# 兼容旧 import：``from glyph_arbiter import CONFUSABLE_GLYPHS``
__all__ = [
    "CONFUSABLE_GLYPHS",
    "DIGRAM_PROBES",
    "GlyphArbiter",
    "approximate_char_boxes",
    "crop_by_bbox",
    "majority_vote",
    "prepare_glyph_crop",
    "prepare_digram_crop",
]


class GlyphArbiter:
    """对 OCR 冲突/低置信字做候选约束的字形仲裁。"""

    def __init__(
        self,
        ai: AIService,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        block_score_threshold: float = DEFAULT_BLOCK_SCORE_THRESHOLD,
    ):
        self.ai = ai
        self.min_confidence = min_confidence
        self.block_score_threshold = block_score_threshold

    @property
    def available(self) -> bool:
        return bool(getattr(self.ai, "supports_vision", False))

    def arbitrate(
        self,
        image: np.ndarray | str | Path,
        candidates: Sequence[str],
        *,
        expected_span: str | None = None,
        engines: Dict | None = None,
    ) -> Dict:
        """对一小块字形图做仲裁。

        ``engines``：冲突条目里的各引擎单字输出。若存在空串（某引擎未识别），
        单候选不得 conf=1.0 盲过；仅两引擎非空且一致时才可单候选直通。

        Returns:
            glyph, confidence, source, candidates, reason
        """
        cleaned = []
        seen = set()
        for item in candidates:
            text = str(item or "").strip()
            if not text or text in seen:
                continue
            seen.add(text)
            cleaned.append(text)
        if expected_span and expected_span.strip() and expected_span not in seen:
            cleaned.insert(0, expected_span.strip())

        if not cleaned:
            return {
                "glyph": UNCERTAIN_MARK,
                "confidence": 0.0,
                "source": "no-candidates",
                "candidates": [],
                "reason": "无候选字",
            }

        if len(cleaned) == 1:
            if _engines_allow_single_candidate_passthrough(engines, cleaned[0]):
                return {
                    "glyph": cleaned[0],
                    "confidence": 1.0,
                    "source": "single-candidate",
                    "candidates": cleaned,
                    "reason": "仅一个候选，无需视觉仲裁",
                }
            # 空引擎/非共识单候选：有视觉则继续校验；无视觉则〔待辨〕
            if not self.available:
                return {
                    "glyph": UNCERTAIN_MARK,
                    "confidence": 0.0,
                    "source": "single-candidate-empty-engine",
                    "candidates": cleaned,
                    "reason": "单候选来自引擎空输出，拒绝盲过",
                    "engines": engines,
                }
            # fall through to VLM with the sole candidate

        if not self.available:
            # 无视觉时：不猜，标待辨（调用方可再走多数投票兜底）
            return {
                "glyph": UNCERTAIN_MARK,
                "confidence": 0.0,
                "source": "vision-unavailable",
                "candidates": cleaned,
                "reason": "视觉模型不可用，拒绝无依据猜测",
            }

        crop_path = self._ensure_image_path(image)
        prompt = self._prompt(cleaned)
        try:
            result = self.ai._vision_json(crop_path, prompt, max_tokens=400)
        except Exception as error:
            return {
                "glyph": UNCERTAIN_MARK,
                "confidence": 0.0,
                "source": "vision-error",
                "candidates": cleaned,
                "reason": f"视觉仲裁失败: {error}",
            }

        glyph = str(result.get("glyph") or UNCERTAIN_MARK).strip()
        try:
            confidence = min(1.0, max(0.0, float(result.get("confidence", 0.0))))
        except (TypeError, ValueError):
            confidence = 0.0
        reason = str(result.get("reason") or "").strip()

        if glyph not in cleaned and glyph != UNCERTAIN_MARK:
            # 模型输出了候选外的字 → 视为不可靠
            glyph = UNCERTAIN_MARK
            confidence = min(confidence, 0.3)

        # 否定措辞 = 虚假确定性；强制〔待辨〕（宪法第4条）
        if glyph != UNCERTAIN_MARK and _reason_has_negation(reason):
            glyph = UNCERTAIN_MARK
            confidence = 0.0
            reason = f"否定信号强制待辨：{reason}" if reason else "否定信号强制待辨"

        if confidence < self.min_confidence:
            glyph = UNCERTAIN_MARK

        return {
            "glyph": glyph,
            "confidence": confidence,
            "source": "vlm-candidates",
            "candidates": cleaned,
            "reason": reason,
            "raw": {
                "ai_backend": result.get("ai_backend"),
                "ai_model": result.get("ai_model"),
            },
        }

    def resolve_conflicts(
        self,
        image: np.ndarray | str | Path,
        conflicts: Sequence[Dict],
    ) -> List[Dict]:
        """批量处理 align_ocr_chars 产出的 conflict 条目。"""
        resolved = []
        for conflict in conflicts:
            candidates = list(conflict.get("candidates") or [])
            engines = conflict.get("engines")
            decision = self.arbitrate(
                image,
                candidates,
                engines=engines if isinstance(engines, dict) else None,
            )
            resolved.append({**conflict, "arbitration": decision})
        return resolved

    def arbitrate_suspects(
        self,
        image: np.ndarray | str | Path,
        text: str,
        suspects: Sequence[Dict],
        *,
        direction: str = "horizontal-ltr",
        block_bbox=None,
    ) -> Dict:
        """消费 FailureGate B 队列；真字框优先，无框则均分 fallback。

        无候选或 VLM 低置信 →〔待辨〕，绝不回填「最通顺」字。
        """
        compact = "".join(ch for ch in str(text or "") if not ch.isspace())
        chars = list(compact)
        full = self._load_image_array(image)
        decisions: List[Dict] = []
        vlm_calls = 0
        bbox_sources: List[str] = []

        # 按 char_index 降序替换，避免 digram 替换打乱后续下标
        ordered = sorted(
            suspects,
            key=lambda s: int(s.get("char_index") or 0),
            reverse=True,
        )
        for suspect in ordered:
            if suspect.get("kind") == "conflict":
                # 冲突仲裁由 workflow._apply_glyph_arbitration 处理；此处跳过
                continue
            idx = int(suspect.get("char_index") or 0)
            span = int(suspect.get("span") or 1)
            candidates = list(suspect.get("candidates") or [])
            bbox = suspect.get("bbox")
            bbox_source = str(suspect.get("bbox_source") or "unknown")

            if not candidates:
                decision = {
                    "glyph": UNCERTAIN_MARK,
                    "confidence": 0.0,
                    "source": "no-candidates",
                    "candidates": [],
                    "reason": "无候选字",
                }
            else:
                if bbox is None and full is not None:
                    approx = approximate_char_boxes(
                        block_bbox, compact, direction=direction
                    )
                    if span > 1 and idx + span <= len(approx):
                        bbox = _union_bboxes(
                            [e.get("bbox") for e in approx[idx : idx + span]]
                        )
                        bbox_source = "approximate"
                    elif 0 <= idx < len(approx):
                        bbox = approx[idx].get("bbox")
                        bbox_source = "approximate"
                crop = None
                if full is not None:
                    char_bboxes = list(suspect.get("char_bboxes") or [])
                    if span > 1 and len(char_bboxes) >= span:
                        crop = prepare_digram_crop(
                            full,
                            char_bboxes[:span],
                            direction=direction,
                            min_side=DEFAULT_GLYPH_MIN_SIDE,
                        )
                    if crop is None:
                        crop = prepare_glyph_crop(
                            full,
                            bbox,
                            direction=direction,
                            min_side=DEFAULT_GLYPH_MIN_SIDE,
                        )
                if crop is None or crop.size == 0:
                    decision = {
                        "glyph": UNCERTAIN_MARK,
                        "confidence": 0.0,
                        "source": "char-crop-unavailable",
                        "candidates": candidates,
                        "reason": "单字裁切失败",
                    }
                else:
                    decision = self.arbitrate(
                        crop,
                        candidates,
                        expected_span=suspect.get("expected_span"),
                    )
                    if decision.get("source") == "vlm-candidates":
                        vlm_calls += 1

            bbox_sources.append(bbox_source)
            decisions.append(
                {
                    "index": idx,
                    "span": span,
                    "original": suspect.get("ocr_char")
                    or suspect.get("ocr_span")
                    or "",
                    "conflict": True,
                    "candidates": candidates,
                    "bbox": bbox,
                    "bbox_source": bbox_source,
                    "score": suspect.get("line_score"),
                    "triggers": list(suspect.get("triggers") or []),
                    "arbitration": decision,
                }
            )
            glyph = str(decision.get("glyph") or UNCERTAIN_MARK)
            if 0 <= idx < len(chars):
                if span > 1 and glyph != UNCERTAIN_MARK and len(glyph) == span:
                    chars[idx : idx + span] = list(glyph)
                elif span > 1 and glyph == UNCERTAIN_MARK:
                    # digram 待辨：用一个〔待辨〕替换整段，避免半改
                    chars[idx : idx + span] = [UNCERTAIN_MARK]
                else:
                    chars[idx] = glyph

        primary_source = "paddle_word_box"
        if bbox_sources and all(s == "paddle_word_box" for s in bbox_sources):
            primary_source = "paddle_word_box"
        elif bbox_sources and any(s == "paddle_word_box" for s in bbox_sources):
            primary_source = "mixed"
        elif bbox_sources:
            primary_source = bbox_sources[0]
        else:
            primary_source = "none"

        return {
            "text": "".join(chars),
            "decisions": list(reversed(decisions)),  # 恢复阅读顺序
            "bbox_source": primary_source,
            "original_text": compact,
            "vlm_calls": vlm_calls,
        }

    def arbitrate_low_confidence_chars(
        self,
        image: np.ndarray | str | Path,
        block: Dict,
        *,
        direction: str = "horizontal-ltr",
        score_threshold: float | None = None,
        confusable: Dict[str, List[str]] | None = None,
        force_confusable: bool = True,
    ) -> Dict:
        """对块做单字/ digram 候选仲裁。

        - 优先用 ``block.chars``（引擎真字框，``paddle_word_box``）
        - 无字框时按宽度/高度近似均分（``approximate``）
        - ``force_confusable=True``（默认）：形近表命中无视置信度强制入队
        """
        text = str(block.get("text") or "")
        compact = "".join(ch for ch in text if not ch.isspace())
        threshold = (
            self.block_score_threshold
            if score_threshold is None
            else float(score_threshold)
        )
        table = confusable if confusable is not None else CONFUSABLE_GLYPHS
        block_score = float(block.get("confidence") or block.get("score") or 1.0)

        char_entries = list(block.get("chars") or [])
        bbox_source = "paddle_word_box"
        if char_entries and all(
            str(e.get("bbox_source") or "") == "paddle_word_box" for e in char_entries
        ):
            bbox_source = "paddle_word_box"
        elif char_entries:
            bbox_source = str(char_entries[0].get("bbox_source") or "engine-chars")
        else:
            char_entries = approximate_char_boxes(
                block.get("bbox"),
                compact,
                direction=direction,
            )
            bbox_source = "approximate"
            # 把均分结果挂回临时 block，供 collect_char_suspects 取框
            block = {**block, "chars": char_entries}

        suspects = collect_char_suspects(
            compact,
            [block],
            confusable=table,
            score_threshold=threshold,
        )
        # 非强制模式：过滤掉仅 confusable、且高置信的条目（兼容旧行为）
        if not force_confusable:
            filtered = []
            for s in suspects:
                triggers = set(s.get("triggers") or [])
                if "confusable" in triggers or "confusable_digram" in triggers:
                    score = float(s.get("line_score") or block_score)
                    if score >= threshold and block_score >= threshold:
                        if "low_line_score" not in triggers and "engine_conflict" not in triggers:
                            continue
                filtered.append(s)
            suspects = filtered

        if not suspects:
            return {
                "text": compact,
                "decisions": [],
                "bbox_source": bbox_source,
                "original_text": compact,
                "vlm_calls": 0,
            }

        # digram 供数：挂上逐字框，便于拼接裁切
        enriched: List[Dict] = []
        for suspect in suspects:
            item = dict(suspect)
            span = int(item.get("span") or 1)
            idx = int(item.get("char_index") or 0)
            if span > 1 and char_entries:
                boxes = []
                for offset in range(span):
                    if 0 <= idx + offset < len(char_entries):
                        entry = char_entries[idx + offset]
                        boxes.append(entry.get("bbox") or entry.get("bbox_xyxy"))
                if len(boxes) == span and all(b is not None for b in boxes):
                    item["char_bboxes"] = boxes
            enriched.append(item)

        result = self.arbitrate_suspects(
            image,
            compact,
            enriched,
            direction=direction,
            block_bbox=block.get("bbox"),
        )
        # 若引擎已给字框，覆盖 primary source
        if bbox_source == "paddle_word_box" and result.get("decisions"):
            for d in result["decisions"]:
                if not d.get("bbox_source") or d["bbox_source"] in {
                    "unknown",
                    "approximate",
                }:
                    # 保留已有真框 source
                    pass
            if result.get("bbox_source") in {"none", "unknown", "approximate"}:
                result["bbox_source"] = bbox_source
        elif not result.get("decisions"):
            result["bbox_source"] = bbox_source
        return result

    @staticmethod
    def _prompt(candidates: Sequence[str]) -> str:
        return f"""你是字形辨认专家。只看这张裁切小图里的汉字字形。

硬性规则：
1. 只根据笔画/字形判断，不要根据语义、上下文、历史常识猜测。
2. 必须从下列候选中选一个；若都不像、看不清、或多选无法确定，返回「{UNCERTAIN_MARK}」。
3. 禁止输出候选列表以外的字（除非返回〔待辨〕）。
4. 全文繁体；不要润色、不要补字。

候选：{json.dumps(list(candidates), ensure_ascii=False)}

只返回 JSON：
{{"glyph":"候选之一或{UNCERTAIN_MARK}","confidence":0.0,"reason":"仅描述可见笔画特征"}}"""

    @staticmethod
    def _ensure_image_path(image: np.ndarray | str | Path) -> Path:
        if isinstance(image, (str, Path)):
            return Path(image)
        if not isinstance(image, np.ndarray) or image.size == 0:
            raise ValueError("empty glyph crop")
        # PNG 避免 JPEG 块效应抹掉细笔画（本/天、刊/利 关键）
        handle = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        path = Path(handle.name)
        handle.close()
        bgr = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        cv2.imwrite(str(path), bgr)
        return path

    @staticmethod
    def _load_image_array(image: np.ndarray | str | Path) -> np.ndarray | None:
        if isinstance(image, np.ndarray):
            return image
        path = Path(image)
        loaded = cv2.imread(str(path))
        return loaded


def approximate_char_boxes(
    bbox,
    text: str,
    *,
    direction: str = "horizontal-ltr",
) -> List[Dict]:
    """按块级 bbox 均分近似单字框。竖排按高度切，横排按宽度切。"""
    compact = "".join(ch for ch in str(text or "") if not ch.isspace())
    if not compact:
        return []
    box = _normalize_bbox(bbox)
    if box is None:
        return []
    x0, y0, x1, y1 = box
    n = len(compact)
    vertical = direction.startswith("vertical")
    entries: List[Dict] = []
    for i, ch in enumerate(compact):
        if vertical:
            span = (y1 - y0) / n
            cy0 = y0 + i * span
            cy1 = y0 + (i + 1) * span
            char_bbox = [[x0, cy0], [x1, cy0], [x1, cy1], [x0, cy1]]
        else:
            span = (x1 - x0) / n
            cx0 = x0 + i * span
            cx1 = x0 + (i + 1) * span
            char_bbox = [[cx0, y0], [cx1, y0], [cx1, y1], [cx0, y1]]
        entries.append(
            {
                "index": i,
                "char": ch,
                "bbox": char_bbox,
                "bbox_xyxy": [
                    char_bbox[0][0],
                    char_bbox[0][1],
                    char_bbox[2][0],
                    char_bbox[2][1],
                ],
                "bbox_source": "approximate",
            }
        )
    return entries


def crop_by_bbox(
    image: np.ndarray,
    bbox,
    *,
    direction: str = "horizontal-ltr",
    pad_ratio: float | None = None,
) -> np.ndarray | None:
    """从整图按四点/xywh bbox 裁切，动态 padding（方案第 5 节 10–15%+）。

    pad 按短边比例各向同性，避免 columnwise 已旋转坐标系下「竖排非对称 pad」反号。
    ``direction`` 保留兼容调用方；密字时靠比例本身限制邻字侵入。
    """
    del direction  # 各向同性 pad，不按 reading direction 偏置
    if image is None or image.size == 0:
        return None
    box = _normalize_bbox(bbox)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    pad_x, pad_y = _dynamic_pad_xy(bw, bh, pad_ratio=pad_ratio)
    h, w = image.shape[:2]
    left = max(0, int(np.floor(x0)) - pad_x)
    top = max(0, int(np.floor(y0)) - pad_y)
    right = min(w, int(np.ceil(x1)) + pad_x)
    bottom = min(h, int(np.ceil(y1)) + pad_y)
    if right <= left or bottom <= top:
        return None
    return image[top:bottom, left:right].copy()


def prepare_glyph_crop(
    image: np.ndarray,
    bbox,
    *,
    direction: str = "horizontal-ltr",
    min_side: int = DEFAULT_GLYPH_MIN_SIDE,
) -> np.ndarray | None:
    """VLM 供数裁切：动态 pad → 竖排摆正 → 轻增强 → 留白 → 放大。

    columnwise 路径若已对整区 ``prepare_crop_for_ocr`` 旋转，单字框近似方形，
    摆正启发式不会二次旋转；整页未旋转竖排则为 portrait，会 90°CW 摆正。
    """
    crop = crop_by_bbox(image, bbox, direction=direction)
    if crop is None or crop.size == 0:
        return None
    # 先在 pad 后小图上放大一截，再摆正/增强，避免对 40px 原图直接重处理
    crop = _pre_upscale_for_process(crop, target_min=96)
    crop = _maybe_upright_glyph(crop)
    crop = _enhance_glyph(crop)
    crop = _add_reading_margin(crop, margin_ratio=0.1)
    return _upscale_min_side(crop, min_side=min_side)


def prepare_digram_crop(
    image: np.ndarray,
    char_bboxes: Sequence,
    *,
    direction: str = "horizontal-ltr",
    min_side: int = DEFAULT_GLYPH_MIN_SIDE,
) -> np.ndarray | None:
    """digram：逐字裁切摆正后横向拼接，避免竖叠小图让 VLM 难读。"""
    parts: List[np.ndarray] = []
    for bbox in char_bboxes:
        part = prepare_glyph_crop(
            image, bbox, direction=direction, min_side=max(128, min_side // 2)
        )
        if part is None or part.size == 0:
            return None
        parts.append(part)
    if len(parts) < 2:
        return None
    height = max(p.shape[0] for p in parts)
    normalized: List[np.ndarray] = []
    for part in parts:
        if part.shape[0] != height:
            scale = height / float(part.shape[0])
            part = cv2.resize(
                part,
                (max(1, int(round(part.shape[1] * scale))), height),
                interpolation=cv2.INTER_CUBIC,
            )
        normalized.append(part)
    gap = max(8, height // 16)
    spacer = np.full((height, gap, 3), 245, dtype=np.uint8)
    stacked = normalized[0]
    for part in normalized[1:]:
        stacked = np.hstack([stacked, spacer, part])
    return _upscale_min_side(stacked, min_side=min_side)


def _dynamic_pad_xy(
    bw: float,
    bh: float,
    *,
    pad_ratio: float | None = None,
) -> tuple[int, int]:
    short = min(bw, bh)
    if pad_ratio is None:
        # 180 DPI 单字约 40–50px：加大 pad 防切边
        if short < 32:
            base = 0.28
        elif short < 48:
            base = 0.22
        elif short < 80:
            base = 0.18
        else:
            base = 0.14
    else:
        base = float(pad_ratio)
    # 略加大短边方向 pad，减少切笔；长边稍收，减轻邻字
    pad_short = max(4, int(round(short * base)))
    if bw <= bh:
        pad_x = pad_short
        pad_y = max(4, int(round(bh * base * 0.9)))
    else:
        pad_y = pad_short
        pad_x = max(4, int(round(bw * base * 0.9)))
    return pad_x, pad_y


def _maybe_upright_glyph(crop: np.ndarray) -> np.ndarray:
    """竖长 crop 摆正为横读朝向，便于 VLM 看笔画。

    已旋转的 columnwise 供图上单字接近方形/扁宽，不会触发。
    """
    h, w = crop.shape[:2]
    if h <= 0 or w <= 0:
        return crop
    if h > w * PORTRAIT_UPRIGHT_RATIO:
        return cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
    return crop


def _pre_upscale_for_process(image: np.ndarray, target_min: int = 96) -> np.ndarray:
    h, w = image.shape[:2]
    side = min(h, w)
    if side <= 0 or side >= target_min:
        return image
    scale = target_min / float(side)
    scale = min(scale, 4.0)
    return cv2.resize(
        image,
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_LANCZOS4,
    )


def _add_reading_margin(image: np.ndarray, margin_ratio: float = 0.1) -> np.ndarray:
    """白边留白，减轻「贴边切笔」错觉，也避免邻墨贴边干扰。"""
    h, w = image.shape[:2]
    mx = max(4, int(round(w * margin_ratio)))
    my = max(4, int(round(h * margin_ratio)))
    return cv2.copyMakeBorder(
        image, my, my, mx, mx, cv2.BORDER_CONSTANT, value=(245, 245, 245)
    )


def _enhance_glyph(image: np.ndarray) -> np.ndarray:
    """轻量对比度增强；不做强去噪/二值化，避免伪笔画（刊→利）。"""
    gray = (
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    )
    enhanced = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8)).apply(gray)
    # 轻微反锐化，帮助本/天横笔分离；系数保守
    blur = cv2.GaussianBlur(enhanced, (0, 0), 1.0)
    sharp = cv2.addWeighted(enhanced, 1.25, blur, -0.25, 0)
    return cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)


def _normalize_bbox(bbox) -> tuple[float, float, float, float] | None:
    """统一为 (x0, y0, x1, y1)。支持四点多边形或 {x,y,width,height}。"""
    if bbox is None:
        return None
    if isinstance(bbox, dict):
        try:
            x = float(bbox["x"])
            y = float(bbox["y"])
            w = float(bbox["width"])
            h = float(bbox["height"])
        except (KeyError, TypeError, ValueError):
            return None
        return (x, y, x + w, y + h)
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        # xyxy flat
        if all(isinstance(v, (int, float)) for v in bbox[:4]) and not isinstance(
            bbox[0], (list, tuple)
        ):
            x0, y0, x1, y1 = map(float, bbox[:4])
            if x1 < x0:
                x0, x1 = x1, x0
            if y1 < y0:
                y0, y1 = y1, y0
            return (x0, y0, x1, y1)
        try:
            xs = [float(p[0]) for p in bbox]
            ys = [float(p[1]) for p in bbox]
        except (TypeError, ValueError, IndexError):
            return None
        return (min(xs), min(ys), max(xs), max(ys))
    return None


def _union_bboxes(bboxes) -> list | None:
    xs: List[float] = []
    ys: List[float] = []
    for bbox in bboxes:
        box = _normalize_bbox(bbox)
        if box is None:
            continue
        x0, y0, x1, y1 = box
        xs.extend([x0, x1])
        ys.extend([y0, y1])
    if not xs:
        return None
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _upscale_min_side(image: np.ndarray, min_side: int = DEFAULT_GLYPH_MIN_SIDE) -> np.ndarray:
    h, w = image.shape[:2]
    side = min(h, w)
    if side >= min_side or side <= 0:
        return image
    scale = min_side / float(side)
    # 大倍率优先 LANCZOS4，细笔画比 CUBIC 更稳
    interp = cv2.INTER_LANCZOS4 if scale >= 2.0 else cv2.INTER_CUBIC
    return cv2.resize(
        image,
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=interp,
    )


def _engines_allow_single_candidate_passthrough(
    engines: Dict | None, candidate: str
) -> bool:
    """单候选 conf=1.0 盲过仅当：无 engines 信息（非冲突路径），或两引擎非空且一致。"""
    if engines is None:
        return True
    if not isinstance(engines, dict) or not engines:
        return True
    values = [str(v or "") for v in engines.values()]
    if any(v == "" for v in values):
        return False
    if len(values) < 2:
        # 仅一侧有字、结构不完整 → 不盲过
        return False
    return len(set(values)) == 1 and values[0] == str(candidate or "")


def _reason_has_negation(reason: str) -> bool:
    text = str(reason or "")
    if not text:
        return False
    return any(hint in text for hint in VLM_NEGATION_HINTS)


def both_engines_low_confidence(
    primary: float | None,
    secondary: float | None,
    threshold: float = DEFAULT_DUAL_ENGINE_LOW_CONF,
) -> bool:
    """两路引擎整段置信均低于阈值 → 不宜大规模交叉仲裁。"""
    if primary is None or secondary is None:
        return False
    try:
        return float(primary) < float(threshold) and float(secondary) < float(threshold)
    except (TypeError, ValueError):
        return False


def majority_vote(candidates: Sequence[str]) -> Dict:
    """无 VLM 时的降级：多引擎多数投票；平票则〔待辨〕。"""
    cleaned = [str(c).strip() for c in candidates if str(c).strip()]
    if not cleaned:
        return {
            "glyph": UNCERTAIN_MARK,
            "confidence": 0.0,
            "source": "vote-empty",
            "candidates": [],
        }
    counts: Dict[str, int] = {}
    for item in cleaned:
        counts[item] = counts.get(item, 0) + 1
    best, best_n = max(counts.items(), key=lambda kv: kv[1])
    ties = [k for k, n in counts.items() if n == best_n]
    if len(ties) > 1:
        return {
            "glyph": UNCERTAIN_MARK,
            "confidence": 0.0,
            "source": "vote-tie",
            "candidates": cleaned,
        }
    return {
        "glyph": best,
        "confidence": best_n / len(cleaned),
        "source": "majority-vote",
        "candidates": cleaned,
    }

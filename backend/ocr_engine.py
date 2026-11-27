"""OCR backend adapter with explicit failures and deterministic reading order."""

from __future__ import annotations

import inspect
import json
import os
import threading
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

# 简→繁：优先 OpenCC(s2t)；装不上则用高频误识简体字对照表。
# 不做繁→简；不改标点、数字、〔待辨〕标记。仅列简繁异形字。
_S2T_FALLBACK: Dict[str, str] = {
    "务": "務",
    "国": "國",
    "现": "現",
    "时": "時",
    "报": "報",
    "场": "場",
    "问": "問",
    "题": "題",
    "创": "創",
    "会": "會",
    "湾": "灣",
    "华": "華",
    "动": "動",
    "韩": "韓",
    "范": "範",
    "发": "發",
    "学": "學",
    "业": "業",
    "经": "經",
    "济": "濟",
    "与": "與",
    "对": "對",
    "这": "這",
    "个": "個",
    "为": "為",
    "从": "從",
    "还": "還",
    "过": "過",
    "来": "來",
    "说": "說",
    "开": "開",
    "关": "關",
    "门": "門",
    "东": "東",
    "万": "萬",
    "两": "兩",
    "无": "無",
    "书": "書",
    "长": "長",
    "电": "電",
    "车": "車",
    "军": "軍",
    "战": "戰",
    "历": "歷",
    "党": "黨",
    "团": "團",
    "员": "員",
    "区": "區",
    "县": "縣",
    "产": "產",
    "资": "資",
    "总": "總",
    "应": "應",
    "当": "當",
    "后": "後",
    "进": "進",
    "运": "運",
    "种": "種",
    "类": "類",
    "号": "號",
    "组": "組",
    "织": "織",
    "续": "續",
    "齐": "齊",
    "复": "復",
    "杂": "雜",
    "认": "認",
    "识": "識",
    "证": "證",
    "议": "議",
    "论": "論",
    "语": "語",
    "读": "讀",
    "写": "寫",
    "记": "記",
    "译": "譯",
    "传": "傳",
    "闻": "聞",
    "声": "聲",
    "处": "處",
    "备": "備",
    "实": "實",
    "验": "驗",
    "势": "勢",
    "态": "態",
    "体": "體",
    "质": "質",
    "图": "圖",
    "画": "畫",
    "观": "觀",
    "觉": "覺",
    "点": "點",
    "线": "線",
    "头": "頭",
    "须": "須",
    "页": "頁",
    "颜": "顏",
    "显": "顯",
    "隐": "隱",
    "尽": "盡",
    "虽": "雖",
    "难": "難",
    "离": "離",
    "丽": "麗",
    "风": "風",
    "飞": "飛",
    "马": "馬",
    "鸟": "鳥",
    "鱼": "魚",
    "龙": "龍",
    "龟": "龜",
    "麦": "麥",
    "黄": "黃",
    "乐": "樂",
    "药": "藥",
    "医": "醫",
    "疗": "療",
    "术": "術",
    "专": "專",
    "兰": "蘭",
    "艺": "藝",
    "广": "廣",
    "庆": "慶",
    "礼": "禮",
    "仪": "儀",
    "节": "節",
    "岁": "歲",
    "余": "餘",
    "优": "優",
    "胜": "勝",
    "负": "負",
    "败": "敗",
    "敌": "敵",
    "击": "擊",
    "杀": "殺",
    "伤": "傷",
    "灵": "靈",
    "梦": "夢",
    "忆": "憶",
    "怀": "懷",
    "忧": "憂",
    "惧": "懼",
    "恋": "戀",
    "爱": "愛",
    "恶": "惡",
    "惊": "驚",
    "惮": "憚",
    "惭": "慚",
    "愤": "憤",
    "愿": "願",
    "恳": "懇",
}

_opencc_s2t = None
_opencc_s2t_failed = False


def _get_opencc_s2t():
    global _opencc_s2t, _opencc_s2t_failed
    if _opencc_s2t_failed:
        return None
    if _opencc_s2t is not None:
        return _opencc_s2t
    try:
        from opencc import OpenCC

        _opencc_s2t = OpenCC("s2t")
        return _opencc_s2t
    except Exception:
        _opencc_s2t_failed = True
        return None


def simplify_to_traditional(text: str) -> str:
    """OCR 输出层简→繁。保护〔待辨〕等标记；标点数字原样。"""
    if not text:
        return text
    # 保护〔待辨〕等全角括号标记，避免被拆字转换
    protect = "〔待辨〕"
    if protect in text:
        parts = str(text).split(protect)
        return protect.join(simplify_to_traditional(p) for p in parts)

    converter = _get_opencc_s2t()
    if converter is not None:
        try:
            return converter.convert(str(text))
        except Exception:
            pass
    # 退路：逐字高频表
    return "".join(_S2T_FALLBACK.get(ch, ch) for ch in str(text))


def _s2t_blocks(blocks: List[Dict]) -> List[Dict]:
    """对 text_blocks / blocks 做简→繁（含 chars[].char）。"""
    out: List[Dict] = []
    for block in blocks or []:
        item = dict(block)
        if "text" in item:
            item["text"] = simplify_to_traditional(str(item.get("text") or ""))
        chars = item.get("chars")
        if isinstance(chars, list):
            converted = []
            for entry in chars:
                if not isinstance(entry, dict):
                    converted.append(entry)
                    continue
                mapped = dict(entry)
                if "char" in mapped:
                    mapped["char"] = simplify_to_traditional(
                        str(mapped.get("char") or "")
                    )
                converted.append(mapped)
            item["chars"] = converted
        out.append(item)
    return out


class OCRUnavailableError(RuntimeError):
    pass


class OCRExecutionError(RuntimeError):
    pass


def align_ocr_chars(
    text_a: str, text_b: str, *, name_a: str = "a", name_b: str = "b"
) -> Dict:
    """逐字符对齐两路 OCR 文本，标记冲突位置。

    空白差异忽略；冲突字进入 ``conflicts``，置信提示为 low。
    """
    a = _compact_for_align(text_a)
    b = _compact_for_align(text_b)
    matcher = SequenceMatcher(a=a, b=b, autojunk=False)
    chars: List[Dict] = []
    conflicts: List[Dict] = []
    index = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for ch in a[i1:i2]:
                chars.append(
                    {
                        "index": index,
                        "char": ch,
                        "engines": {name_a: ch, name_b: ch},
                        "conflict": False,
                    }
                )
                index += 1
            continue
        span_a = a[i1:i2]
        span_b = b[j1:j2]
        # 不对齐长度时按位置拉链，缺侧用空串
        width = max(len(span_a), len(span_b))
        for offset in range(width):
            ca = span_a[offset] if offset < len(span_a) else ""
            cb = span_b[offset] if offset < len(span_b) else ""
            if ca and cb and ca == cb:
                chars.append(
                    {
                        "index": index,
                        "char": ca,
                        "engines": {name_a: ca, name_b: cb},
                        "conflict": False,
                    }
                )
            else:
                candidates = [c for c in (ca, cb) if c]
                conflict = {
                    "index": index,
                    "char": ca or cb or "",
                    "engines": {name_a: ca, name_b: cb},
                    "conflict": True,
                    "candidates": list(dict.fromkeys(candidates)),
                    "confidence_hint": "low",
                }
                chars.append(conflict)
                conflicts.append(conflict)
            index += 1
    consensus = "".join(
        item["char"] for item in chars if item["char"] and not item.get("conflict")
    )
    # 冲突处仍放入首个候选，便于下游替换
    consensus_with_conflicts = "".join(
        (
            item["candidates"][0]
            if item.get("conflict") and item.get("candidates")
            else item["char"]
        )
        for item in chars
        if item.get("char") or (item.get("conflict") and item.get("candidates"))
    )
    return {
        "chars": chars,
        "conflicts": conflicts,
        "conflict_count": len(conflicts),
        "consensus_text": consensus_with_conflicts or consensus,
        "engines": [name_a, name_b],
    }


def _compact_for_align(text: str) -> str:
    return "".join(ch for ch in str(text or "") if not ch.isspace())


def _paddle_line_chars(
    words, boxes, *, line_score: float
) -> List[Dict]:
    """把 text_word + text_word_boxes 规范成 chars[]。

    每字：``{char, bbox_xyxy, bbox, line_score, index, bbox_source}``。
    ``bbox_source`` 固定为 ``paddle_word_box``。
    """
    if words is None or boxes is None:
        return []
    # text_word 可能是字符列表，或整行字符串列表；统一成单字序列
    chars: List[str] = []
    if isinstance(words, str):
        chars = list(words)
    elif isinstance(words, (list, tuple)):
        for item in words:
            token = str(item or "")
            if len(token) == 1:
                chars.append(token)
            else:
                chars.extend(list(token))
    else:
        return []

    box_list = list(boxes) if isinstance(boxes, (list, tuple)) else []
    if not chars or not box_list:
        return []
    # 字数与框数不一致时截到较短一侧，避免错位
    n = min(len(chars), len(box_list))
    entries: List[Dict] = []
    for i in range(n):
        xyxy = _as_xyxy(box_list[i])
        if xyxy is None:
            continue
        x0, y0, x1, y1 = xyxy
        entries.append(
            {
                "char": chars[i],
                "bbox_xyxy": [x0, y0, x1, y1],
                "bbox": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                "line_score": float(line_score),
                "index": i,
                "bbox_source": "paddle_word_box",
            }
        )
    return entries


def _as_xyxy(box) -> list[float] | None:
    """支持 [x1,y1,x2,y2] 或四点多边形 → xyxy。"""
    if box is None:
        return None
    arr = np.asarray(box, dtype=np.float32)
    if arr.ndim == 1 and arr.size >= 4:
        x0, y0, x1, y1 = [float(v) for v in arr[:4]]
    elif arr.ndim == 2 and arr.shape[0] >= 2 and arr.shape[1] >= 2:
        xs = arr[:, 0]
        ys = arr[:, 1]
        x0, y0, x1, y1 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
    else:
        return None
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return [x0, y0, x1, y1]


class OCREngine:
    def __init__(
        self,
        use_gpu: bool = False,
        backend: str = "auto",
        paddle_version: str | None = None,
        multi_engine: bool | None = None,
    ):
        self.use_gpu = use_gpu
        self.requested_backend = backend.strip().lower()
        self.paddle_version = paddle_version or os.getenv(
            "OCR_PADDLE_VERSION", "PP-OCRv6"
        )
        self._paddle_lock = threading.Lock()
        self.backend = "unavailable"
        self.engine_ready = False
        self.ocr = None
        self.load_error = None
        self.secondary_engine: OCREngine | None = None
        self.secondary_backend: str | None = None
        if self.requested_backend not in {"auto", "paddleocr", "rapidocr"}:
            self.load_error = f"Unsupported OCR backend: {backend}"
            return

        candidates = (
            ("paddleocr", "rapidocr")
            if self.requested_backend == "auto"
            else (self.requested_backend,)
        )
        errors = []
        for candidate in candidates:
            try:
                if candidate == "paddleocr":
                    self._load_paddle()
                else:
                    self._load_rapid()
                self.backend = candidate
                self.engine_ready = True
                break
            except Exception as error:
                errors.append(f"{candidate}: {error}")

        if not self.engine_ready:
            self.load_error = "; ".join(errors)
            return

        enable_multi = (
            multi_engine
            if multi_engine is not None
            else os.getenv("OCR_MULTI_ENGINE", "true").lower()
            in {"1", "true", "yes", "on"}
        )
        if enable_multi:
            self._try_load_secondary()

    def _load_paddle(self) -> None:
        from paddleocr import PaddleOCR

        parameters = inspect.signature(PaddleOCR).parameters
        if "ocr_version" in parameters:
            self.ocr = PaddleOCR(
                lang="ch",
                ocr_version=self.paddle_version,
                device="gpu:0" if self.use_gpu else "cpu",
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                enable_mkldnn=False,  # Disable OneDNN to avoid "illegal instruction" error
            )
        else:
            self.ocr = PaddleOCR(
                use_angle_cls=True,
                lang="ch",
                use_gpu=self.use_gpu,
                show_log=False,
                enable_mkldnn=False,  # Disable OneDNN to avoid "illegal instruction" error
            )

    def _load_rapid(self) -> None:
        from rapidocr_onnxruntime import RapidOCR

        self.ocr = RapidOCR()

    def _try_load_secondary(self) -> None:
        """可选第二引擎：已装才用，不装不报错。"""
        if not self.engine_ready:
            return
        other = "paddleocr" if self.backend == "rapidocr" else "rapidocr"
        try:
            secondary = OCREngine(
                use_gpu=self.use_gpu,
                backend=other,
                paddle_version=self.paddle_version,
                multi_engine=False,  # 避免递归加载
            )
        except Exception:
            return
        if secondary.engine_ready:
            self.secondary_engine = secondary
            self.secondary_backend = other

    def health(self) -> Dict:
        return {
            "backend": self.backend,
            "requested_backend": self.requested_backend,
            "ready": self.engine_ready,
            "gpu_requested": self.use_gpu,
            "model_version": (
                self.paddle_version if self.backend == "paddleocr" else None
            ),
            "secondary_backend": self.secondary_backend,
            "multi_engine": bool(self.secondary_engine),
            "error": self.load_error,
        }

    def recognize_consensus(
        self, image: np.ndarray | str | Path, direction: str = "horizontal-ltr"
    ) -> Dict:
        """主引擎 OCR；若有第二引擎则对齐并标冲突。第二引擎失败不影响主结果。"""
        primary = self.recognize(image, direction)
        primary["engines"] = [self.backend]
        primary["conflicts"] = []
        primary["char_alignment"] = None
        primary["secondary_text"] = ""
        if not self.secondary_engine:
            return primary
        try:
            secondary = self.secondary_engine.recognize(image, direction)
        except Exception as error:
            primary.setdefault("quality", {})
            flags = list(primary.get("quality", {}).get("flags") or [])
            flags.append("secondary-ocr-failed")
            primary["quality"]["flags"] = flags
            primary["secondary_error"] = str(error)
            return primary

        alignment = align_ocr_chars(
            primary.get("full_text") or "",
            secondary.get("full_text") or "",
            name_a=self.backend,
            name_b=self.secondary_backend or "secondary",
        )
        primary["engines"] = [self.backend, self.secondary_backend]
        primary["secondary_text"] = secondary.get("full_text") or ""
        primary["secondary_confidence"] = secondary.get("confidence") or 0.0
        primary["char_alignment"] = alignment
        primary["conflicts"] = alignment.get("conflicts") or []
        if primary["conflicts"]:
            # 冲突存在时略降整段置信，提示下游仲裁
            primary["confidence"] = min(float(primary.get("confidence") or 0.0), 0.7)
            quality = dict(primary.get("quality") or {})
            flags = list(quality.get("flags") or [])
            if "engine-conflict" not in flags:
                flags.append("engine-conflict")
            quality["flags"] = flags
            primary["quality"] = quality
        return primary

    def recognize(
        self, image: np.ndarray | str | Path, direction: str = "horizontal-ltr"
    ) -> Dict:
        if not self.engine_ready:
            raise OCRUnavailableError(self.load_error or "No OCR backend is installed")
        source = str(image) if isinstance(image, (str, Path)) else image
        try:
            if self.backend == "rapidocr":
                raw, _ = self.ocr(source)
                blocks = self._rapid_blocks(raw or [])
            elif callable(getattr(self.ocr, "predict", None)):
                with self._paddle_lock:
                    raw = self._paddle_predict(source)
                blocks = self._paddle_v3_blocks(raw)
            else:
                with self._paddle_lock:
                    raw = self.ocr.ocr(source, cls=True)
                blocks = self._paddle_blocks(raw[0] if raw and raw[0] else [])
        except Exception as error:
            raise OCRExecutionError(str(error)) from error

        # Vertical crops are rotated by prepare_crop_for_ocr before reaching
        # the engine, so their OCR blocks are now horizontally ordered.
        blocks = self._sort(
            blocks, "horizontal-ltr" if direction == "vertical-rtl" else direction
        )
        for index, block in enumerate(blocks, 1):
            block["reading_order"] = index
        blocks = _s2t_blocks(blocks)
        confidence = (
            sum(block["confidence"] for block in blocks) / len(blocks)
            if blocks
            else 0.0
        )
        full_text = "\n".join(block["text"] for block in blocks)
        return {
            "text_blocks": blocks,
            "full_text": full_text,
            "total_blocks": len(blocks),
            "confidence": confidence,
            "quality": assess_quality(full_text, confidence, len(blocks)),
            "engine": self.backend,
        }

    def recognize_text(self, image_path: str) -> Dict:
        return self.recognize(image_path)

    def recognize_whole_page(
        self, image: np.ndarray | str | Path, direction: str = "vertical-rtl"
    ) -> Dict:
        """整页 OCR：竖排图先旋转 90°CW，再将 bbox 映射回原图坐标。

        full_text 的阅读顺序可能仍杂乱（引擎按检测顺序），顺序交给 AI 聚合处理；
        本方法只保证内容全覆盖与坐标正确。
        """
        if not self.engine_ready:
            raise OCRUnavailableError(self.load_error or "No OCR backend is installed")

        if isinstance(image, (str, Path)):
            loaded = cv2.imread(str(image))
            if loaded is None:
                raise OCRExecutionError(f"Cannot load image: {image}")
            image = loaded

        orig_h, orig_w = image.shape[:2]
        rotate = direction == "vertical-rtl"
        ocr_image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE) if rotate else image

        try:
            blocks = self._ocr_to_blocks(ocr_image)
        except Exception as error:
            raise OCRExecutionError(str(error)) from error

        if rotate:
            # 旋转空间 (xr, yr) → 原图 (x, y) = (yr, H - xr)
            # 对应 OpenCV ROTATE_90_CLOCKWISE 的逆映射。
            for block in blocks:
                block["bbox"] = self._map_bbox_from_rotate_90_cw(block["bbox"], orig_h)
                if block.get("chars"):
                    block["chars"] = [
                        _map_char_entry_from_rotate_90_cw(entry, orig_h)
                        for entry in block["chars"]
                    ]

        # 原图空间按阅读方向排序（仅作提示；最终顺序由 AI 判定）
        blocks = self._sort(blocks, direction)
        for index, block in enumerate(blocks, 1):
            block["block_id"] = index
            block["reading_order"] = index

        blocks = _s2t_blocks(blocks)
        confidence = (
            sum(block["confidence"] for block in blocks) / len(blocks)
            if blocks
            else 0.0
        )
        full_text = "\n".join(block["text"] for block in blocks)
        return {
            "blocks": blocks,
            "full_text": full_text,
            "total_blocks": len(blocks),
            "confidence": confidence,
            "quality": assess_quality(full_text, confidence, len(blocks)),
            "engine": self.backend,
        }

    @staticmethod
    def _map_bbox_from_rotate_90_cw(
        bbox: List[List[float]], orig_h: int
    ) -> List[List[float]]:
        """Map a 4-point polygon from 90°-CW rotated space back to original image."""
        return [[float(yr), float(orig_h - xr)] for xr, yr in bbox]

    def _paddle_predict(self, source):
        """Paddle predict；优先开 return_word_box 拿真单字框。"""
        predict = self.ocr.predict
        try:
            return predict(source, return_word_box=True)
        except TypeError:
            return predict(source)

    def _ocr_to_blocks(self, image: np.ndarray) -> List[Dict]:
        """Run the configured OCR backend on an image array; return raw blocks."""
        if self.backend == "rapidocr":
            raw, _ = self.ocr(image)
            return self._rapid_blocks(raw or [])
        if callable(getattr(self.ocr, "predict", None)):
            with self._paddle_lock:
                raw = self._paddle_predict(image)
            return self._paddle_v3_blocks(raw)
        with self._paddle_lock:
            raw = self.ocr.ocr(image, cls=True)
        return self._paddle_blocks(raw[0] if raw and raw[0] else [])

    def _rapid_blocks(self, raw: List) -> List[Dict]:
        blocks = []
        for index, item in enumerate(raw, 1):
            if not item or len(item) < 3:
                continue
            bbox, text, score = item[:3]
            blocks.append(
                {
                    "block_id": index,
                    "text": str(text),
                    "confidence": float(score),
                    "bbox": [[float(p[0]), float(p[1])] for p in bbox],
                }
            )
        return blocks

    def _paddle_blocks(self, raw: List) -> List[Dict]:
        blocks = []
        for index, item in enumerate(raw, 1):
            bbox, result = item
            blocks.append(
                {
                    "block_id": index,
                    "text": str(result[0]),
                    "confidence": float(result[1]),
                    "bbox": [[float(p[0]), float(p[1])] for p in bbox],
                }
            )
        return blocks

    def _paddle_v3_blocks(self, raw: List) -> List[Dict]:
        if isinstance(raw, (dict, str)) or hasattr(raw, "json"):
            raw = [raw]

        blocks = []
        for item in raw or []:
            payload = getattr(item, "json", item)
            if callable(payload):
                payload = payload()
            if isinstance(payload, str):
                payload = json.loads(payload)
            if not isinstance(payload, dict):
                continue

            payload = payload.get("res", payload)
            texts = payload.get("rec_texts")
            scores = payload.get("rec_scores")
            texts = [] if texts is None else texts
            scores = [] if scores is None else scores
            polygons = payload.get("rec_polys")
            if polygons is None:
                polygons = payload.get("dt_polys")
            if polygons is None:
                polygons = payload.get("rec_boxes")
            if polygons is None:
                continue

            text_words = payload.get("text_word")
            text_word_boxes = payload.get("text_word_boxes")
            if not isinstance(text_words, list):
                text_words = None
            if not isinstance(text_word_boxes, list):
                text_word_boxes = None

            for index, text in enumerate(texts):
                if index >= len(polygons) or not str(text).strip():
                    continue
                points = np.asarray(polygons[index], dtype=np.float32)
                if points.ndim == 1 and points.size == 4:
                    left, top, right, bottom = points.tolist()
                    points = np.asarray(
                        [[left, top], [right, top], [right, bottom], [left, bottom]],
                        dtype=np.float32,
                    )
                if points.ndim != 2 or points.shape[1] < 2:
                    continue
                confidence = float(scores[index]) if index < len(scores) else 0.0
                chars = _paddle_line_chars(
                    text_words[index] if text_words and index < len(text_words) else None,
                    (
                        text_word_boxes[index]
                        if text_word_boxes and index < len(text_word_boxes)
                        else None
                    ),
                    line_score=confidence,
                )
                block = {
                    "block_id": len(blocks) + 1,
                    "text": str(text),
                    "confidence": confidence,
                    "bbox": [
                        [float(point[0]), float(point[1])] for point in points
                    ],
                }
                if chars:
                    block["chars"] = chars
                blocks.append(block)
        return blocks

    def _sort(self, blocks: List[Dict], direction: str) -> List[Dict]:
        def center(block: Dict):
            points = block["bbox"]
            return sum(p[0] for p in points) / len(points), sum(
                p[1] for p in points
            ) / len(points)

        if direction == "vertical-rtl":
            return sorted(
                blocks, key=lambda block: (-center(block)[0], center(block)[1])
            )
        return sorted(blocks, key=lambda block: (center(block)[1], center(block)[0]))


def _map_char_entry_from_rotate_90_cw(entry: Dict, orig_h: int) -> Dict:
    """把单字框从 90°CW 旋转空间映回原图，同步 bbox / bbox_xyxy。"""
    mapped = dict(entry)
    bbox = entry.get("bbox")
    if bbox:
        quad = OCREngine._map_bbox_from_rotate_90_cw(bbox, orig_h)
        mapped["bbox"] = quad
        xs = [p[0] for p in quad]
        ys = [p[1] for p in quad]
        mapped["bbox_xyxy"] = [min(xs), min(ys), max(xs), max(ys)]
    elif entry.get("bbox_xyxy"):
        x0, y0, x1, y1 = [float(v) for v in entry["bbox_xyxy"][:4]]
        quad = OCREngine._map_bbox_from_rotate_90_cw(
            [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], orig_h
        )
        mapped["bbox"] = quad
        xs = [p[0] for p in quad]
        ys = [p[1] for p in quad]
        mapped["bbox_xyxy"] = [min(xs), min(ys), max(xs), max(ys)]
    return mapped


def prepare_crop_for_ocr(
    image: np.ndarray, direction: str = "horizontal-ltr"
) -> np.ndarray:
    # OCR engines are much more reliable on horizontal lines than on narrow
    # traditional vertical columns. Rotate only the vertical crop; the region
    # metadata still preserves the original historical reading direction.
    if direction == "vertical-rtl":
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    denoised = cv2.fastNlMeansDenoising(
        gray, None, h=5, templateWindowSize=7, searchWindowSize=21
    )
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(denoised)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


def assess_quality(text: str, confidence: float, block_count: int) -> Dict:
    """Return explainable local-OCR quality signals for UI and routing."""
    compact = "".join((text or "").split())
    flags = []
    if not compact:
        flags.append("empty")
    if confidence < 0.5:
        flags.append("low-confidence")
    elif confidence < 0.72:
        flags.append("medium-confidence")
    if compact and len(compact) < 4:
        flags.append("too-short")
    if block_count == 0:
        flags.append("no-text-blocks")
    repeated = sum(1 for left, right in zip(compact, compact[1:]) if left == right)
    if len(compact) >= 8 and repeated / max(1, len(compact) - 1) > 0.35:
        flags.append("repeated-characters")
    if "empty" in flags or "no-text-blocks" in flags or "low-confidence" in flags:
        status = "needs_review"
    elif flags:
        status = "check"
    else:
        status = "pass"
    return {"status": status, "score": round(float(confidence), 4), "flags": flags}

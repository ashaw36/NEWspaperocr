"""OCR 引擎适配层：单栏/单行 crop -> 文本。

主引擎 qwen-vl-ocr（阿里百炼）：一行调用只喂一条竖栏，避免模型在多栏图里串栏。
保留本地 RapidOCR 作为离线回退与交叉校验。
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .layout import Box, Segment


# 简体专用字（繁体报纸不应出现）。用于标记 VLM 编造/改写。
_SIMPLIFIED_CHARS = set(
    "们为这国报时间会说长见现场问题创动发学业绩经济与对还过来开关门东万两无书电车军战历党团员区县产资总应当进运种类号组织认识计划处该结构级网络数据设备声义务农村"
)


def _has_simplified(text: str) -> bool:
    return any(ch in _SIMPLIFIED_CHARS for ch in text)


# --------------------------------------------------------------------------- #
# crop 预处理
# --------------------------------------------------------------------------- #


def crop_segment(
    image: np.ndarray,
    bbox: Box,
    pad_x: int = 2,
    pad_y: int = 2,
    min_width: int = 0,
    min_height: int = 0,
    upscale: float = 1.0,
) -> np.ndarray:
    h, w = image.shape[:2]
    x0, y0, x1, y1 = bbox
    x0 = max(0, x0 - pad_x)
    y0 = max(0, y0 - pad_y)
    x1 = min(w, x1 + pad_x)
    y1 = min(h, y1 + pad_y)
    crop = image[y0:y1, x0:x1].copy()
    if crop.size == 0:
        return crop
    ch, cw = crop.shape[:2]
    scale = 1.0
    if min_width and cw < min_width:
        scale = max(scale, min_width / cw)
    if min_height and ch < min_height:
        scale = max(scale, min_height / ch)
    scale = max(scale, upscale)
    if scale > 1.01:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return crop


def _hash_crop(crop: np.ndarray, engine: str) -> str:
    ok, buf = cv2.imencode(".png", crop)
    payload = buf.tobytes() if ok else crop.tobytes()
    return hashlib.sha1(engine.encode() + payload).hexdigest()


# --------------------------------------------------------------------------- #
# 本地 RapidOCR（回退 / 校验）
# --------------------------------------------------------------------------- #


class LocalSegmentOCR:
    name = "rapidocr-local"

    def __init__(self) -> None:
        from rapidocr_onnxruntime import RapidOCR

        self._ocr = RapidOCR()
        self._lock = threading.Lock()

    def recognize(self, crop: np.ndarray) -> Tuple[str, float]:
        if crop.size == 0:
            return "", 0.0
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        # 竖条转横排；识别器对两种 90° 方向都稳定
        rotated = cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)
        rotated = cv2.cvtColor(rotated, cv2.COLOR_GRAY2BGR)
        if rotated.shape[1] > 32:
            rotated = cv2.resize(
                rotated, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC
            )
        with self._lock:
            result, _ = self._ocr(rotated, use_det=False, use_cls=False, use_rec=True)
        if not result:
            return "", 0.0
        texts = [str(item[1]) for item in result]
        scores = [float(item[-1]) for item in result if item[-1] is not None]
        return "".join(texts), float(np.mean(scores)) if scores else 0.0

    def recognize_segments(
        self,
        image: np.ndarray,
        segments: Sequence[Dict],
        progress: Optional[Callable[[int, int], None]] = None,
    ) -> None:
        total = len(segments)
        for i, seg in enumerate(segments, 1):
            pad = max(2, int(float(seg.get("font_size") or 20) * 0.12))
            crop = crop_segment(
                image,
                tuple(seg["bbox"]),
                pad_x=pad,
                pad_y=pad,
                min_width=24,
            )
            try:
                text, conf = self.recognize(crop)
            except Exception as exc:
                text, conf = "", 0.0
                seg["engine"] = f"{self.name}:error:{exc}"
            seg["text"] = text
            seg["confidence"] = conf
            seg.setdefault("engine", self.name)
            if progress:
                progress(i, total)

    def stats(self) -> Dict:
        return {}


# --------------------------------------------------------------------------- #
# Qwen-VL-OCR
# --------------------------------------------------------------------------- #


class QwenSegmentOCR:
    name = "qwen-vl-ocr"

    def __init__(self, max_workers: int = 8, max_retries: int = 3) -> None:
        from qwen_ocr import QwenColumnOCR

        self._client = QwenColumnOCR()
        if not self._client.available:
            raise RuntimeError(self._client.error or "qwen-vl-ocr unavailable")
        self.max_workers = max_workers
        self.max_retries = max_retries
        self._lock = threading.Lock()
        self._cache_path: Optional[Path] = None
        self._cache: Dict[str, str] = {}
        self._stats = {"calls": 0, "cache_hits": 0, "failures": 0}

    # -- cache ------------------------------------------------------------- #
    def load_cache(self, path: Path) -> None:
        self._cache_path = path
        if path.exists():
            try:
                self._cache = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                self._cache = {}

    def save_cache(self) -> None:
        if self._cache_path is None:
            return
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache_path.write_text(
            json.dumps(self._cache, ensure_ascii=False), encoding="utf-8"
        )

    # -- single ------------------------------------------------------------ #
    def recognize(self, crop: np.ndarray, orientation: str = "vertical") -> Tuple[str, float]:
        key = _hash_crop(crop, self.name)
        with self._lock:
            if key in self._cache:
                self._stats["cache_hits"] += 1
                return self._cache[key], 0.95
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                result = self._client.recognize_crop(
                    crop,
                    direction="vertical-rtl" if orientation == "vertical" else "horizontal-ltr",
                    max_tokens=4000,
                )
                text = (result.get("full_text") or "").strip()
                with self._lock:
                    self._stats["calls"] += 1
                    self._cache[key] = text
                return text, 0.95
            except Exception as exc:  # 限流/网络/审核
                last_error = exc
                time.sleep(min(8.0, 1.2 * (2**attempt)))
        with self._lock:
            self._stats["failures"] += 1
        raise RuntimeError(f"qwen-vl-ocr failed: {last_error}")

    # -- batch ------------------------------------------------------------- #
    def recognize_segments(
        self,
        image: np.ndarray,
        segments: Sequence[Dict],
        progress: Optional[Callable[[int, int], None]] = None,
    ) -> None:
        """就地把识别结果写回 segment["text"] / ["confidence"]。"""
        done = 0
        total = len(segments)

        def work(seg: Dict):
            pad = max(2, int(float(seg.get("font_size") or 20) * 0.12))
            x0, y0, x1, y1 = [int(v) for v in seg["bbox"]]
            font = max(8.0, float(seg.get("font_size") or 20))
            crop = crop_segment(
                image,
                (x0, y0, x1, y1),
                pad_x=pad,
                pad_y=pad,
                min_width=28,
                upscale=1.0,
            )
            text, conf = self.recognize(crop, orientation=seg.get("orientation", "vertical"))
            # 超长护栏：一栏能装的字数由栏高/字高决定；
            # 模型输出显著超出，多半是编造或串栏，切块重识别。
            expected = max(4, int((y1 - y0) / font))
            flags = list(seg.get("flags") or [])
            if seg.get("orientation") == "vertical" and len(text) > expected * 2.2 and (y1 - y0) > 360:
                chunks = []
                n = 2 if len(text) < expected * 4 else 3
                step = (y1 - y0) // n
                for i in range(n):
                    a = y0 + i * step
                    b = min(y1, a + step + int(font))
                    part = crop_segment(image, (x0, a, x1, b), pad_x=pad, pad_y=2, min_width=28)
                    part_text, _ = self.recognize(part, orientation="vertical")
                    chunks.append(part_text)
                rebuilt = "".join(chunks)
                if rebuilt.strip():
                    text = rebuilt
                    flags.append("rechunked")
            if _has_simplified(text):
                flags.append("simplified")
            if seg.get("orientation") == "vertical" and len(text) > expected * 2.2:
                flags.append("too_long")
            seg["flags"] = flags
            return seg, text, conf

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {pool.submit(work, seg): seg for seg in segments}
            for future in as_completed(futures):
                seg = futures[future]
                try:
                    seg, text, conf = future.result()
                    seg["text"] = text
                    seg["confidence"] = conf
                    seg["engine"] = self.name
                except Exception as exc:
                    seg["text"] = ""
                    seg["confidence"] = 0.0
                    seg["engine"] = f"{self.name}:error:{exc}"
                done += 1
                if progress:
                    progress(done, total)

    def stats(self) -> Dict:
        with self._lock:
            return dict(self._stats)


def make_engine(name: str, max_workers: int = 8) -> object:
    name = (name or "qwen").lower()
    if name in {"qwen", "qwen-vl-ocr", "dashscope"}:
        return QwenSegmentOCR(max_workers=max_workers)
    if name in {"local", "rapidocr"}:
        return LocalSegmentOCR()
    raise ValueError(f"unknown engine: {name}")

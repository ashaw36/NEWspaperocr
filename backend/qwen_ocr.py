"""列级/区域级 qwen-vl-ocr（阿里百炼 DashScope，OpenAI 兼容）。

硬约束：禁止整页调用——百炼内容审核会对整页报纸图返回
InternalError.Algo.DataInspectionFailed；列/区域 crop 不触发。

喂图结论（2026-12-02 实测，返乡运动会之垦殖班 / 晶報页）：
直接喂竖排原 crop（仅轻度去噪+CLAHE，不旋转）明显优于
prepare_crop_for_ocr 的 90°CW 横排喂法——正文能正确读出「京失守」「組織」等，
旋转后易乱码或大幅漏字。故默认 ORIENTATION=vertical。
"""

from __future__ import annotations

import base64
import os
import tempfile
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
from dotenv import load_dotenv

# 列/区 OCR 专用 prompt；与整页 prompt 分离，避免误用。
COLUMN_OCR_PROMPT_VERTICAL = """这是从民国竖排繁体报纸裁切出的一个栏目区域。请按阅读顺序完整誊录其中的文字。
要求：
1. 竖排繁体，栏内从上到下；若含多栏则从右到左。
2. 保留繁体字、异体字和原文标点，不要转简体。
3. 保留换行层次，不要粘成一行。
4. 无法辨认的字标「〔待辨〕」，绝不编造。
5. 只输出誊录文字，不要解释。
"""

COLUMN_OCR_PROMPT_HORIZONTAL = """这是从民国繁体报纸裁切出的一个横排区域（报头/日期/栏花等）。
要求：
1. 报头大字按传统习惯从右到左阅读（例如应输出「晶報」而非「報晶」）；日期与小字同样按原版阅读顺序。
2. 保留繁体字、异体字和原文标点，不要转简体。
3. 保留换行层次，不要粘成一行。
4. 无法辨认的字标「〔待辨〕」，绝不编造。
5. 只输出誊录文字，不要解释。
"""

# 仅当 COLUMNWISE_QWEN_ORIENTATION=rotated 时使用（竖排原图被旋转成横排后）。
COLUMN_OCR_PROMPT_ROTATED = """这是从民国竖排繁体报纸裁切后顺时针旋转90度得到的横排图。请按从左到右、从上到下完整誊录其中的文字。
要求：
1. 保留繁体字、异体字和原文标点，不要转简体。
2. 保留换行层次，不要粘成一行。
3. 无法辨认的字标「〔待辨〕」，绝不编造。
4. 只输出誊录文字，不要解释。
"""


def _env_flag(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


def _load_env() -> None:
    """优先 backend/.env，再回退 cwd。"""
    backend_env = Path(__file__).resolve().parent / ".env"
    load_dotenv(backend_env)
    load_dotenv()


def columnwise_qwen_enabled(direction: str | None = None) -> bool:
    """COLUMNWISE_OCR_ENGINE=auto|qwen|local。

    auto/qwen：columnwise 路径下凡有 key 即对区域 crop 启用 qwen
   （含报头等 horizontal-ltr 区；整页仍禁止）。direction 参数保留兼容。
    """
    _load_env()
    engine = (os.getenv("COLUMNWISE_OCR_ENGINE") or "auto").strip().lower()
    if engine in {"off", "local", "rapidocr", "paddleocr", "0", "false", "no"}:
        return False
    if engine not in {"auto", "qwen", "qwen-vl-ocr", "on", "true", "1", "yes"}:
        return False
    if not (os.getenv("QWEN_API_KEY") or "").strip():
        return False
    # direction 保留给调用方过滤；auto 不再因 horizontal 报头跳过 qwen。
    _ = direction
    return True


def qwen_orientation() -> str:
    """vertical（默认，实测更准）| rotated（走 prepare_crop 同款 90°CW）。"""
    _load_env()
    value = (os.getenv("COLUMNWISE_QWEN_ORIENTATION") or "vertical").strip().lower()
    return "rotated" if value in {"rotated", "horizontal", "rotate", "90"} else "vertical"


class QwenColumnOCR:
    """区域/列级 OCR；输入裁剪图，输出文本。不可用于整页。"""

    def __init__(self) -> None:
        _load_env()
        self.api_key = (os.getenv("QWEN_API_KEY") or "").strip()
        self.base_url = (
            os.getenv("QWEN_BASE_URL")
            or "https://dashscope.aliyuncs.com/compatible-mode/v1"
        ).rstrip("/")
        self.model = (
            os.getenv("QWEN_MODEL")
            or os.getenv("QWEN_VISION_MODEL")
            or "qwen-vl-ocr"
        )
        self.client = None
        self.error: str | None = None
        self.orientation = qwen_orientation()
        if not self.api_key:
            self.error = "QWEN_API_KEY is not configured"
            return
        try:
            from openai import OpenAI

            self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        except Exception as exc:  # pragma: no cover - import/env failures
            self.error = str(exc)

    @property
    def available(self) -> bool:
        return self.client is not None

    def health(self) -> Dict:
        return {
            "available": self.available,
            "model": self.model,
            "base_url": self.base_url,
            "orientation": self.orientation,
            "error": self.error,
        }

    @staticmethod
    def prepare_crop(
        image: np.ndarray, *, orientation: str = "vertical"
    ) -> np.ndarray:
        """轻度增强。默认不旋转；rotated 时 90°CW（仅兼容开关）。"""
        if image is None or getattr(image, "size", 0) == 0:
            raise ValueError("empty crop image")
        prepared = image
        if orientation == "rotated":
            prepared = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        gray = (
            cv2.cvtColor(prepared, cv2.COLOR_BGR2GRAY)
            if prepared.ndim == 3
            else prepared.copy()
        )
        denoised = cv2.fastNlMeansDenoising(
            gray, None, h=5, templateWindowSize=7, searchWindowSize=21
        )
        enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(denoised)
        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

    def recognize_crop(
        self,
        image: np.ndarray | str | Path,
        *,
        direction: str = "vertical-rtl",
        max_tokens: int = 2000,
    ) -> Dict:
        """对单列/单区域裁剪图做 OCR。禁止传入整页大图。"""
        if not self.available:
            raise RuntimeError(self.error or "qwen-vl-ocr unavailable")

        if isinstance(image, (str, Path)):
            arr = cv2.imread(str(image))
            if arr is None:
                raise RuntimeError(f"Cannot read crop image: {image}")
        else:
            arr = image

        # 粗粒度整页防护：异常大的 crop 直接拒绝，避免误触发审核。
        h, w = arr.shape[:2]
        if h * w > 4_500_000:  # ~2120x2120
            raise RuntimeError(
                "拒绝疑似整页的超大 crop（qwen-vl-ocr 整页会被内容审核拦截）；"
                "请仅传入列级/区域级裁剪图"
            )

        orientation = self.orientation
        is_vertical = str(direction or "").startswith("vertical")
        # 横排区域（报头等）不旋转；竖排默认也不旋转（实测更准）
        if not is_vertical:
            orientation = "vertical"
        prepared = self.prepare_crop(arr, orientation=orientation)
        if orientation == "rotated" and is_vertical:
            prompt = COLUMN_OCR_PROMPT_ROTATED
        elif is_vertical:
            prompt = COLUMN_OCR_PROMPT_VERTICAL
        else:
            prompt = COLUMN_OCR_PROMPT_HORIZONTAL

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            cv2.imwrite(str(tmp_path), prepared)
            text = self._call_vision(tmp_path, prompt, max_tokens=max_tokens)
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass

        text = (text or "").strip()
        confidence = 0.92 if text else 0.0
        block = {
            "text": text,
            "confidence": confidence,
            "bbox": [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]],
            "bbox_xyxy": [0, 0, w - 1, h - 1],
            "engine": "qwen-vl-ocr",
        }
        return {
            "full_text": text,
            "confidence": confidence,
            "text_blocks": [block] if text else [],
            "blocks": [block] if text else [],
            "engines": ["qwen-vl-ocr"],
            "conflicts": [],
            "orientation": orientation,
            "quality": {
                "status": "pass" if text else "needs_review",
                "score": confidence,
                "flags": [] if text else ["empty"],
            },
        }

    def _call_vision(self, image_path: Path, prompt: str, max_tokens: int) -> str:
        b64 = base64.b64encode(image_path.read_bytes()).decode()
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        },
                    ],
                }
            ],
            max_tokens=max_tokens,
            temperature=0.0,
        )
        content = response.choices[0].message.content
        return content if isinstance(content, str) else (content or "")

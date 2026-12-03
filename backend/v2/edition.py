"""可读版阶段（规格驱动）：按人工确认的文章框，逐篇裁剪转写。

这是"文章框提议 → 人工确认 → 逐篇转写"产品流程的执行端。
每篇文章只调用一次视觉模型（可多框拼接），不再逐块调用。

规格 JSON：
{
  "label": "晶報 1927-12-15",
  "articles": [
    {"title": "...", "type": "news|ad|notice|masthead",
     "boxes": [[x0,y0,x1,y1], ...], "engine": "vl|ocr"}
  ]
}
"""

from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import cv2

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover
    load_dotenv = None

PROMPT_VERTICAL = """这是民国竖排报纸中一篇文章的裁剪图。阅读顺序：最右一栏从上到下，然后向左换栏。
请完整誊录：先标题，再正文；严格按栏序；保留繁体，不改写、不补字、不概括；无法辨认标〔待辨〕。
只输出文字，不要解释。"""


def _client():
    if load_dotenv:
        load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    from openai import OpenAI

    return OpenAI(
        api_key=os.getenv("QWEN_API_KEY"),
        base_url=os.getenv("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    )


def transcribe_box(client, image, box, engine: str = "vl", retries: int = 3) -> str:
    x0, y0, x1, y1 = [int(v) for v in box]
    crop = image[max(0, y0):y1, max(0, x0):x1]
    if crop.size == 0:
        return ""
    ok, buf = cv2.imencode(".png", crop)
    b64 = base64.b64encode(buf.tobytes()).decode()
    model = "qwen3-vl-plus" if engine == "vl" else "qwen3.5-ocr"
    last = ""
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": PROMPT_VERTICAL},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ]}],
                temperature=0,
                max_tokens=4000,
            )
            last = (resp.choices[0].message.content or "").strip()
            if last:
                return last
        except Exception as exc:
            last = f"〔识别失败：{exc}〕"
            time.sleep(1.5 * (attempt + 1))
    return last


def run(image_path: str, spec_path: str, out_md: str) -> Dict:
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    image = cv2.imread(image_path)
    if image is None:
        raise RuntimeError(f"cannot read {image_path}")
    client = _client()
    for art in spec["articles"]:
        parts = []
        for box in art.get("boxes", []):
            parts.append(transcribe_box(client, image, box, art.get("engine", "vl")))
        art["body"] = "\n".join(p for p in parts if p)
        art["chars"] = len("".join(art["body"].split()))

    news = [a for a in spec["articles"] if a.get("type") != "ad"]
    ads = [a for a in spec["articles"] if a.get("type") == "ad"]
    lines = [f'# {spec.get("label", Path(image_path).stem)}', ""]
    lines += [
        f"> 可读版：人工确认文章框 + 逐篇转写。共 **{len(news)}** 篇正文/栏目，**{len(ads)}** 则广告。",
        "",
        "## 文章清单",
        "",
        "| # | 标题 | 类型 | 字数 |",
        "|---|---|---|---|",
    ]
    for i, a in enumerate(news + ads, 1):
        lines.append(f'| {i} | {a["title"]} | {"广告" if a.get("type")=="ad" else a.get("type","新闻")} | {a["chars"]} |')
    lines += ["", "---", ""]
    for i, a in enumerate(news, 1):
        lines += [f'## {i}. {a["title"]}', f'*{a.get("type","news")}*', "", a["body"], "", "---", ""]
    if ads:
        lines += ["## 广告", ""]
        for a in ads:
            lines += [f'### {a["title"]}', "", a["body"], ""]
    Path(out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(out_md).write_text("\n".join(lines), encoding="utf-8")
    Path(out_md).with_suffix(".json").write_text(
        json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return spec


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="按文章框逐篇转写生成可读版")
    parser.add_argument("image")
    parser.add_argument("spec")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run(args.image, args.spec, args.out)
    print("done")

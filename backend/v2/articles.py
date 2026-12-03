"""文章级重组：只用文本模型决定"哪些栏属于同一篇、顺序如何"。

模型不允许改写或补写正文；它只输出栏目编号。正文一律由 OCR 原文拼接，
所以即使模型出错，也不会污染识别结果（最坏是分错组，不会编造内容）。
"""

from __future__ import annotations

import json
import os
import re

import numpy as np
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv

PROMPT = """你是民国报纸的版面编辑。下面给出按版面位置排列的"文本块"列表。
一个文本块是同一竖栏内连续的若干行；同一篇报道可能跨多个文本块和多个栏。

任务：把这些文本块组织成"文章"。规则：
1. 只能使用给出的文本块编号，绝不能编造、改写、删减或补充任何文字。
2. 同一篇文章的文本块应语义接续；标题块归入其正文。
3. 广告、启事、书目、報頭单列，kind 标为 ad 或 masthead。
4. 无法确定的块归入 kind="unknown"，不要强行合并。
5. 按原报纸阅读顺序输出文章列表（先上后下，同一行内从右到左）。
6. 标题取标题块原文；没有标题就取正文开头 12 字加「…」。

只输出 JSON：
{"articles":[{"title":"...","kind":"news|ad|notice|masthead|unknown","blocks":["b0001","b0002"]}]}
"""


def build_blocks(layout: Dict) -> List[Dict]:
    """把 layout 的 segment 合并成段落块。

    同一栏内相邻（y 间隙小）的检测段属于同一段文字；跨大间隙或跨栏另起一块。
    """
    blocks: List[Dict] = []
    for region in layout.get("regions", []):
        for col in region.get("columns", []):
            segs = [
                s
                for s in col.get("segments", [])
                if (s.get("text") or "").strip()
            ]
            if not segs:
                continue
            segs.sort(key=lambda s: s["bbox"][1])
            current: List[Dict] = []

            def flush() -> None:
                if not current:
                    return
                text = ""
                for seg in current:
                    piece = (seg.get("text") or "").strip()
                    if text and piece and text[-min(8, len(text)):] == piece[: min(8, len(piece))]:
                        continue
                    text += piece
                bid = f"b{len(blocks):04d}"
                flags = sorted(
                    {f for seg in current for f in (seg.get("flags") or [])}
                )
                blocks.append(
                    {
                        "id": bid,
                        "flags": flags,
                        "x": int((current[0]["bbox"][0] + current[0]["bbox"][2]) / 2),
                        "y0": min(s["bbox"][1] for s in current),
                        "y1": max(s["bbox"][3] for s in current),
                        "text": text.strip(),
                        "font_size": float(np.median([s.get("font_size") or 0 for s in current])),
                        "region": region["index"],
                        "column": col["index"],
                    }
                )

            prev = None
            for seg in segs:
                if prev is not None:
                    gap = seg["bbox"][1] - prev["bbox"][3]
                    if gap > max(12.0, float(seg.get("font_size") or 20) * 1.6):
                        flush()
                        current = []
                current.append(seg)
                prev = seg
            flush()
    return blocks


def _load_env() -> None:
    backend_env = Path(__file__).resolve().parent.parent / ".env"
    load_dotenv(backend_env)
    load_dotenv()


class ArticleGrouper:
    def __init__(self) -> None:
        _load_env()
        self.api_key = (os.getenv("DEEPSEEK_API_KEY") or "").strip()
        self.base_url = (os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com").rstrip("/")
        self.model = (os.getenv("DEEPSEEK_MODEL") or "deepseek-chat").strip()
        self.client = None
        self.error = None
        if not self.api_key:
            self.error = "DEEPSEEK_API_KEY not configured"
            return
        try:
            from openai import OpenAI

            self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        except Exception as exc:  # pragma: no cover
            self.error = str(exc)

    @property
    def available(self) -> bool:
        return self.client is not None

    def group(self, blocks: List[Dict], max_chars: int = 60000) -> Dict:
        """blocks: [{"id","x","y0","y1","text"}]，按版面顺序排列。"""
        if not self.available:
            raise RuntimeError(self.error or "AI unavailable")
        listings = []
        used = 0
        for blk in blocks:
            text = (blk.get("text") or "").strip()
            if not text:
                continue
            used += len(text)
            listings.append(
                f'[{blk["id"]}] x={blk.get("x")} y={blk.get("y0")}-{blk.get("y1")} '
                f'font={blk.get("font_size", 0):.0f}\n{text}'
            )
        payload = "\n\n".join(listings)[:max_chars]
        prompt = PROMPT + "\n\n文本块列表：\n" + payload
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=8000,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content or "{}"
        return json.loads(content)


def regroup(layout: Dict, grouper: Optional[ArticleGrouper] = None) -> Dict:
    """把 layout 的段落块交给模型分组，返回 articles；失败时抛错由调用方降级。"""
    grouper = grouper or ArticleGrouper()
    blocks = build_blocks(layout)
    if not blocks:
        return {"articles": [], "blocks": [], "coverage": 0.0}
    by_id = {b["id"]: b for b in blocks}
    order_index = {b["id"]: i for i, b in enumerate(blocks)}
    result = grouper.group(blocks)
    articles: List[Dict] = []
    seen = set()
    for art in result.get("articles", []):
        ids = [bid for bid in art.get("blocks", []) if bid in by_id and bid not in seen]
        if not ids:
            continue
        # 模型可能把版面另一端的块并进来。按版面顺序排序，
        # 并在序号跳变处切断：一篇文章在版面上必须近似连续。
        ids = sorted(set(ids), key=lambda bid: order_index[bid])
        title = (art.get("title") or "").strip()
        kind = art.get("kind") or "news"
        runs: List[List[str]] = [ids]
        if kind != "unknown":
            runs = []
            for bid in ids:
                if runs and order_index[bid] - order_index[runs[-1][-1]] <= 8:
                    runs[-1].append(bid)
                else:
                    runs.append([bid])
        for run_i, run in enumerate(runs):
            body = "\n".join(by_id[bid]["text"] for bid in run)
            articles.append(
                {
                    "title": title if run_i == 0 else (title + "（续）" if title else "（续）"),
                    "kind": kind,
                    "block_ids": run,
                    "body": body,
                    "chars": len(body),
                    "source_chars": sum(len(by_id[bid]["text"]) for bid in run),
                }
            )
            seen.update(run)

    leftover = [b for b in blocks if b["id"] not in seen]
    if leftover:
        articles.append(
            {
                "title": "未归类文本块",
                "kind": "unknown",
                "block_ids": [b["id"] for b in leftover],
                "body": "\n".join(b["text"] for b in leftover),
                "chars": sum(len(b["text"]) for b in leftover),
                "source_chars": sum(len(b["text"]) for b in leftover),
            }
        )
    total = sum(len(b["text"]) for b in blocks)
    return {
        "articles": articles,
        "blocks": blocks,
        "coverage": round(sum(a["source_chars"] for a in articles) / max(1, total), 4),
    }


def to_markdown(result: Dict, page_label: str = "") -> str:
    lines: List[str] = []
    if page_label:
        lines.append(f"# {page_label}\n")
    for i, art in enumerate(result.get("articles", []), 1):
        kind = art.get("kind", "news")
        tag = {
            "ad": "（广告）",
            "notice": "（启事）",
            "masthead": "（报头）",
            "unknown": "（待归类）",
        }.get(kind, "")
        title = art.get("title") or f"文章 {i}"
        lines.append(f"\n## {title}{tag}\n")
        lines.append(f"<!-- 文本块 {', '.join(art.get('block_ids', []))} -->\n")
        lines.append(art.get("body", "").strip() + "\n")
    return "\n".join(lines)

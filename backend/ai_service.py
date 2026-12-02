"""Optional vision and language model services for layout, correction and research."""

from __future__ import annotations

import base64
import io
import json
import mimetypes
import os
import re
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv

from article_binder import bind_article_units, units_for_prompt
from proofread_guard import assemble_articles_from_units, merge_proofread_into_base

# 忠实校对宪法。聚合层：正文由确定性拼接生成；LLM 只做单字级校对。
# 〔待辨〕只允许单字级替换填空；填字 ≠ 补写内容。禁止生成/改写正文。
UNCERTAIN_MARK = "〔待辨〕"

FAITHFULNESS_CONSTITUTION = f"""
【忠实校对宪法——必须遵守，优先级高于通顺与美观】
你是校对员，不是誊录员/写手。输入正文已由确定性逻辑按阅读顺序拼好；你【不得】重新生成、扩写、缩写、调序或改写任何句子。

1. 只允许两种操作：
   ① 单字替换：仅在有明显字形证据（或字形+上下文双重确证）时，把 OCR 错字改成正确单字；
   ② 把输入中已有的「{UNCERTAIN_MARK}」填成最可能的单个汉字。
2. 硬约束——字数严格一致：校对后各篇 body / 全文紧凑字数须与输入基本一致；仅因「{UNCERTAIN_MARK}」(4字符)→单字 允许极少量缩短。禁止增字、删字、合并句、拆句。
3. 禁止新增任何 OCR 原文不存在的字、句、段；禁止白话改写、现代化、润色、同义替换、调换篇序或段序。
4. 保留繁体、异体字、旧字形、历史用语、原文标点与原文换行。
5. 标题已给定：原样保留，不得改写、归纳或新拟标题。
6. 填了「{UNCERTAIN_MARK}」须在 corrections 记录（original="{UNCERTAIN_MARK}", corrected=所填字, reason=..., confidence≤0.5）。
7. 无把握的单字纠错宁可不改；不确定的「{UNCERTAIN_MARK}」可保留。

【硬性禁止】
- 禁止将历史措辞改成现代说法（例如「今本」→「今天」、「幾十年來」→「十幾年來」）。
- 禁止无依据改时间、数字、人名、地名、机构名、报刊名。
- 禁止整句替换、同义改写、补写背景、引用现代史知识。
- 禁止输出 OCR 原文中找不到对应的连续字串（例如凭空出现现代人物/事件）。
- 旧约定「□」一律先视为待辨位置，再按填字策略处理。

【自检（输出 JSON 前逐条默查）】
- 是否只做了单字替换 / 填「{UNCERTAIN_MARK}」？
- 有没有新增原文没有的字句？有则删回。
- 有没有改标题、调序、润色？有则复原。
- 字数是否与输入一致（除填待辨外）？
""".strip()


class AIUnavailableError(RuntimeError):
    pass


class AIResponseError(RuntimeError):
    pass


class AIInsufficientBalanceError(AIResponseError):
    pass


class AIService:
    def __init__(self):
        load_dotenv()
        self.backend, self.model, self.vision_model, self.client, self.error = (
            "unavailable",
            None,
            None,
            None,
            None,
        )
        provider = os.getenv("AI_PROVIDER", "").strip().lower()
        if provider in {"deepseek", "deepseek-chat", "deepseek-reasoner"} or (
            not provider and os.getenv("DEEPSEEK_API_KEY")
        ):
            self._init_openai_compatible(
                "deepseek",
                os.getenv("DEEPSEEK_API_KEY"),
                os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
                os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            )
            self.vision_model = os.getenv("DEEPSEEK_VISION_MODEL", "deepseek-flash")
        elif provider == "anthropic" or (
            not provider and os.getenv("ANTHROPIC_API_KEY")
        ):
            try:
                from anthropic import Anthropic

                self.client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
                self.backend = "anthropic"
                self.model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")
                self.vision_model = self.model
            except Exception as error:
                self.error = str(error)
        elif provider == "openai" or (not provider and os.getenv("OPENAI_API_KEY")):
            self._init_openai_compatible(
                "openai",
                os.getenv("OPENAI_API_KEY"),
                os.getenv("OPENAI_MODEL", "gpt-4o"),
                os.getenv("OPENAI_BASE_URL"),
            )
            self.vision_model = os.getenv("OPENAI_VISION_MODEL", self.model)

    def _init_openai_compatible(
        self, backend: str, api_key: str | None, model: str, base_url: str | None
    ) -> None:
        if not api_key:
            self.error = f"{backend.upper()} API key is not configured"
            return
        try:
            from openai import OpenAI

            options = {"api_key": api_key}
            if base_url:
                options["base_url"] = base_url.rstrip("/")
            self.client = OpenAI(**options)
            self.backend = backend
            self.model = model
        except Exception as error:
            self.error = str(error)

    @property
    def available(self) -> bool:
        return self.client is not None

    @property
    def supports_vision(self) -> bool:
        return self.available and bool(self.vision_model)

    def health(self) -> Dict:
        return {
            "available": self.available,
            "backend": self.backend,
            "model": self.model,
            "vision": self.supports_vision,
            "error": self.error,
        }

    def enrich_layout(self, image_path: str | Path, layout: Dict) -> Dict:
        prompt = f"""Analyze the attached historical Chinese newspaper page. Image evidence is primary.
Return one JSON object with layout_type, reading_direction and regions. Coordinates must be normalized 0..1.
Create tight, non-overlapping regions for distinct visual units. Keep every ordinary vertical text column separate;
do not merge neighboring columns. Split masthead, date/publication details, headline, contents panel and body columns.
Use right-to-left column reading order, top-to-bottom within each vertical column. Do not assign the whole page to one
article: use a new article_id when a clear headline or visual divider starts a new item; otherwise use a shared ID only
for continuous article columns. Allowed labels: masthead, title, subtitle, body, caption, metadata, advertisement,
ignore. Allowed directions: vertical-rtl, horizontal-ltr. Return at most 24 regions. Include id, order, label,
article_id, direction, bbox, confidence and notes for every region.

CRITICAL vertical headline (label=title) bbox rules — common failure is shifting the box one column into body text:
1. A vertical headline is a thin tall strip of large type: typically width 0.015–0.055 of the page, height/width ≥ 3.
2. Place the title bbox ON the large headline glyphs themselves, NOT on the neighboring dense body column.
3. In vertical-rtl pages the headline strip usually sits immediately to the RIGHT of its first body column (higher x).
4. Do not widen a title box into adjacent columns; keep it tight around the headline characters (slight pad OK).
5. Scan the WHOLE page and create a title region for EVERY visible headline, including short 2–4 char boxed titles and commemorative titles (examples often missed: 金華宴 / 小旅館 / 晶報六週紀念別刊 / 返鄉運動會之籌備). Missing a readable headline is a critical error.
6. Put the readable headline wording into notes as「標題：…」so downstream can verify the crop.

Computer-vision proposal for reference only:
{json.dumps(layout, ensure_ascii=False)}

Return {{"layout_type":"vertical-columns|mixed|grid|horizontal-rows","reading_direction":"vertical-rtl|horizontal-ltr","regions":[...]}}"""
        return self._vision_json(image_path, prompt, max_tokens=6000)

    def transcribe_region(
        self, image_path: str | Path, region: Dict, page_number: int
    ) -> Dict:
        prompt = f"""你是民国报刊忠实誊录员。只转写第 {page_number} 页这一裁切区域的原文，不得改写。

{FAITHFULNESS_CONSTITUTION}

区域标签：{region.get('label')}；阅读方向：{region.get('direction')}。
只读本裁切图内可见字形；保留繁体、异体字、旧字形、原文标点与栏内顺序。
不可靠辨认的单字用「{UNCERTAIN_MARK}」。若整块不可辨，text 置空并在 uncertain 说明范围，不得编造。
只返回 JSON：{{"text":"逐字誊录","uncertain":"无法辨认的字或跨度说明","confidence":0.0}}
若裁切不是文字，返回空 text。"""
        result = self._vision_json(image_path, prompt, max_tokens=2200)
        result["text"] = str(result.get("text", "")).strip()
        result["uncertain"] = str(result.get("uncertain", "")).strip()
        try:
            result["confidence"] = min(
                1.0, max(0.0, float(result.get("confidence", 0.0)))
            )
        except (TypeError, ValueError):
            result["confidence"] = 0.0
        return result

    def compose_page(
        self, page_number: int, regions: List[Dict], page_text: str = ""
    ) -> Dict:
        prompt = f"""你是民国报刊单字校对员。将第 {page_number} 页已核验的区域转写按原序组装；不得生成新文字。

{FAITHFULNESS_CONSTITUTION}

只使用区域转写中已有的文字；不得添加区域中不存在的内容。按 region order 与 article_id 拼栏。
对「{UNCERTAIN_MARK}」只做单字级替换填空；严禁新增句子/段落；字数须与输入严格一致（仅填待辨可略缩短）。
只返回 JSON，含 corrected_text、articles（id,title,text）、corrections（region_id,original,corrected,reason,confidence）、warnings。

区域证据：
{json.dumps(regions, ensure_ascii=False)}

本地 OCR 仅作冲突对照，不得覆盖清晰的视觉誊录：
{page_text}"""
        return self._text_json(prompt, max_tokens=5000)

    def correct_page(
        self,
        page_number: int,
        regions: List[Dict],
        page_text: str = "",
        page_image: str | Path | None = None,
    ) -> Dict:
        compact = [
            {
                "region_id": region["region_id"],
                "order": region["order"],
                "label": region["label"],
                "article_id": region["article_id"],
                "direction": region["direction"],
                "raw_text": region.get("raw_text", ""),
                "confidence": region.get("confidence", 0),
                "quality": region.get("quality", {}),
            }
            for region in regions
        ]
        prompt = f"""你是民国报刊单字校对员。校对第 {page_number} 页 OCR 草稿；不得生成新文字。

{FAITHFULNESS_CONSTITUTION}

OCR 文本是底稿。利用 region order、label、article_id 组织文章，但正文只能来自 OCR。
仅在字形证据充分时做单字纠正；「{UNCERTAIN_MARK}」只做单字级替换填空并标低置信。
禁止现代化、禁止润色改写、禁止虚增扩写；字数须与输入严格一致。只返回 JSON，含 corrected_text、articles（id, title, text）、
corrections（region_id, original, corrected, reason, confidence）、warnings。

OCR 区域：
{json.dumps(compact, ensure_ascii=False)}

经人工修订后的整页 OCR 草稿（仅作提示，不是无可质疑的原文）：
{page_text}"""
        if page_image and self.supports_vision:
            try:
                result = self._vision_json(page_image, prompt, max_tokens=6000)
                result.setdefault("transcription_mode", "vision")
                return result
            except AIInsufficientBalanceError:
                raise
            except Exception as error:
                # Text correction remains a safe fallback when the vision
                # provider is unavailable or rejects a large page image.
                result = self._text_json(prompt, max_tokens=5000)
                result.setdefault("warnings", []).append(
                    "视觉校正调用失败，已回退到文本语义校正；请复核低置信度区域。"
                )
                result["transcription_mode"] = "text-fallback"
                return result
        result = self._text_json(prompt, max_tokens=5000)
        result.setdefault("transcription_mode", "text")
        return result

    def aggregate_whole_page(
        self,
        page_number: int,
        blocks: List[Dict],
        columns: List[Dict],
        page_image: str | Path | None = None,
        direction: str = "vertical-rtl",
        hint: str = "",
    ) -> Dict:
        """跨栏聚合整页 OCR 文本块为结构化文章；失败时由调用方降级，不强制抛错。

        ``hint`` 非空时追加到 prompt 末尾（重试兜底用）；默认空字符串保持原 prompt。
        """
        compact_blocks = [
            {
                "block_id": block.get("block_id", index),
                "text": block.get("text", ""),
                "confidence": block.get("confidence", 0),
                "bbox": block.get("bbox"),
                "column_index": block.get("column_index", 0),
            }
            for index, block in enumerate(blocks, 1)
        ]
        total_chars = sum(len(item["text"]) for item in compact_blocks)
        if total_chars > 60000 and columns:
            return self._aggregate_whole_page_chunked(
                page_number, compact_blocks, columns, page_image, direction, hint=hint
            )
        return self._aggregate_whole_page_once(
            page_number, compact_blocks, columns, page_image, direction, hint=hint
        )

    def aggregate_by_regions(
        self,
        page_number: int,
        regions_with_ordered_text: List[Dict],
        page_image: str | Path | None = None,
        direction: str = "vertical-rtl",
        hint: str = "",
    ) -> Dict:
        """确定性拼接正文 + LLM 仅单字校对（带防幻觉对齐回退）。

        1) article_binder 锁定标题-正文并按阅读顺序排好；
        2) 直接拼接各 region OCR 原文得到 articles / corrected_text；
        3) LLM 只做单字替换与填〔待辨〕；
        4) 对齐校验失败则整段回退 OCR。
        ``hint`` 非空时追加到校对 prompt（重试兜底用）。
        """
        del page_image  # 禁止整页视觉调用；校对只走文本
        units = bind_article_units(regions_with_ordered_text, direction=direction)
        compact_units = units_for_prompt(units)
        spatial_n = sum(1 for u in units if u.get("bind_method") == "spatial")
        aid_n = sum(1 for u in units if u.get("bind_method") == "article_id")
        bind_warning = (
            f"栏目绑定：{sum(1 for u in units if u.get('bound'))}/{len(units)} 单元已锁定"
            f"（空间 {spatial_n} / article_id兜底 {aid_n}）；"
            f"未绑定 {sum(1 for u in units if not u.get('bound'))} 个（保守处理）。"
        )

        base = assemble_articles_from_units(compact_units, direction=direction)
        base = self._normalize_aggregate_result(base, direction)
        warnings = list(base.get("warnings") or [])
        warnings.insert(0, bind_warning)
        warnings.append("正文由确定性拼接生成；LLM 仅单字校对，不参与生成。")
        base["warnings"] = warnings
        base["article_units"] = compact_units

        if not self.available or not compact_units:
            base["transcription_mode"] = "deterministic-assemble"
            return base

        try:
            proofread = self._proofread_units_once(
                page_number, base, compact_units, direction, hint=hint
            )
            result = merge_proofread_into_base(base, proofread)
        except Exception as error:
            # 校对为增强项：余额不足/网络失败等一律回退确定性拼接，不让整页失败
            result = dict(base)
            result.setdefault("warnings", []).append(
                f"单字校对调用失败，已保留确定性拼接稿: {error}"
            )
            result["transcription_mode"] = "deterministic-assemble"

        result["article_units"] = compact_units
        # 合并绑定告警（merge 可能覆盖 warnings 顺序）
        merged_warnings = list(result.get("warnings") or [])
        if bind_warning not in merged_warnings:
            merged_warnings.insert(0, bind_warning)
        result["warnings"] = merged_warnings
        return self._normalize_aggregate_result(result, direction)

    def _aggregate_by_regions_prompt(
        self, page_number: int, units: List[Dict], direction: str, hint: str = ""
    ) -> str:
        """兼容旧测试名：现为单字校对 prompt。"""
        base = assemble_articles_from_units(units, direction=direction)
        return self._proofread_units_prompt(
            page_number, base, units, direction, hint=hint
        )

    def _aggregate_by_units_prompt(
        self, page_number: int, units: List[Dict], direction: str, hint: str = ""
    ) -> str:
        base = assemble_articles_from_units(units, direction=direction)
        return self._proofread_units_prompt(
            page_number, base, units, direction, hint=hint
        )

    def _proofread_units_prompt(
        self,
        page_number: int,
        base: Dict,
        units: List[Dict],
        direction: str,
        hint: str = "",
    ) -> str:
        articles = base.get("articles") or []
        prompt = f"""你是民国报刊【单字校对员】。第 {page_number} 页正文已由确定性逻辑按阅读顺序拼好，你不得重新生成或改写。

页面阅读方向：{direction}（仅供理解栏序；禁止调序）。

{FAITHFULNESS_CONSTITUTION}

输入 articles 的 id/title/subtitle/body 必须原样结构返回：
- title / subtitle：原样复制，禁止改动；
- body：只允许单字替换与把「{UNCERTAIN_MARK}」填成单字；禁止增删字句、禁止调序；
- corrected_text：按输入 articles 顺序，标题单独成行写在对应正文前拼接（与输入结构一致）；
- 若无明显错字也无可填「{UNCERTAIN_MARK}」，原样返回即可。

只返回一个 JSON 对象：
{{"articles":[{{"id":"unit-1","title":"...","subtitle":"...","body":"...","direction":"{direction}"}}],"corrected_text":"...","corrections":[{{"unit_id":"...","original":"...","corrected":"...","reason":"...","confidence":0.0}}],"warnings":[]}}

已拼好的文章（只校对，不重写）：
{json.dumps(articles, ensure_ascii=False)}

单元元数据（只读，勿跨单元搬字）：
{json.dumps(units, ensure_ascii=False)}"""
        if hint:
            prompt = f"{prompt}\n\n{hint}"
        return prompt

    def _proofread_units_once(
        self,
        page_number: int,
        base: Dict,
        units: List[Dict],
        direction: str,
        hint: str = "",
    ) -> Dict:
        prompt = self._proofread_units_prompt(
            page_number, base, units, direction, hint=hint
        )
        # 明确不用整页视觉：避免审核拦截与「看图编造」
        result = self._text_json(prompt, max_tokens=8000)
        result.setdefault("transcription_mode", "text-proofread")
        return self._normalize_aggregate_result(result, direction)

    def _aggregate_by_units_once(
        self,
        page_number: int,
        units: List[Dict],
        page_image: str | Path | None,
        direction: str,
        hint: str = "",
    ) -> Dict:
        """兼容旧路径：确定性底稿 + 文本校对。"""
        del page_image
        base = assemble_articles_from_units(units, direction=direction)
        base = self._normalize_aggregate_result(base, direction)
        if not self.available:
            return base
        try:
            proofread = self._proofread_units_once(
                page_number, base, units, direction, hint=hint
            )
            return merge_proofread_into_base(base, proofread)
        except Exception as error:
            base.setdefault("warnings", []).append(
                f"单字校对调用失败，已保留确定性拼接稿: {error}"
            )
            return base

    def _aggregate_by_regions_once(
        self,
        page_number: int,
        regions_or_units: List[Dict],
        page_image: str | Path | None,
        direction: str,
        hint: str = "",
    ) -> Dict:
        return self._aggregate_by_units_once(
            page_number, regions_or_units, page_image, direction, hint=hint
        )

    def _aggregate_by_units_chunked(
        self,
        page_number: int,
        units: List[Dict],
        page_image: str | Path | None,
        direction: str,
        hint: str = "",
    ) -> Dict:
        """大页保护：确定性拼接不依赖分块；校对按单元分批。"""
        del page_image
        base = assemble_articles_from_units(units, direction=direction)
        base = self._normalize_aggregate_result(base, direction)
        if not self.available:
            base.setdefault("warnings", []).append(
                "大页仅做确定性拼接（AI 不可用）。"
            )
            return base

        batches: List[List[Dict]] = []
        current: List[Dict] = []
        current_chars = 0
        for unit in units:
            n = len(str(unit.get("ordered_text") or ""))
            if current and current_chars + n > 50000:
                batches.append(current)
                current = []
                current_chars = 0
            current.append(unit)
            current_chars += n
        if current:
            batches.append(current)

        # 按 batch 校对后再按 unit_id 合并回底稿
        proof_by_id: Dict[str, Dict] = {}
        corrections: List[Dict] = []
        warnings: List[str] = list(base.get("warnings") or [])
        for batch_index, batch in enumerate(batches, 1):
            batch_base = assemble_articles_from_units(batch, direction=direction)
            try:
                part = self._proofread_units_once(
                    page_number, batch_base, batch, direction, hint=hint
                )
            except Exception as error:
                warnings.append(f"校对批次 {batch_index} 失败: {error}")
                continue
            for article in part.get("articles") or []:
                proof_by_id[str(article.get("id") or "")] = article
            corrections.extend(part.get("corrections") or [])
            warnings.extend(part.get("warnings") or [])

        proofread = {
            "articles": [
                proof_by_id.get(str(a.get("id") or ""), a)
                for a in (base.get("articles") or [])
            ],
            "corrected_text": "",
            "corrections": corrections,
            "warnings": warnings
            + ["大页已按绑定单元分批校对后合并；正文底稿为确定性拼接。"],
        }
        return merge_proofread_into_base(base, proofread)

    def _aggregate_by_regions_chunked(
        self,
        page_number: int,
        units: List[Dict],
        page_image: str | Path | None,
        direction: str,
        hint: str = "",
    ) -> Dict:
        return self._aggregate_by_units_chunked(
            page_number, units, page_image, direction, hint=hint
        )

    def _aggregate_prompt(
        self,
        page_number: int,
        blocks: List[Dict],
        columns: List[Dict],
        direction: str,
        hint: str = "",
    ) -> str:
        prompt = f"""你是民国报刊单字校对员兼排序员。输入是第 {page_number} 页竖排繁体民国报纸的整页 OCR 文本块（含坐标与列索引）。
阅读方向：{direction}（列右→左、列内上→下；column_index 越小越靠右）。
列带元信息（仅作阅读顺序提示，允许不完美）：
{json.dumps(columns, ensure_ascii=False)}

{FAITHFULNESS_CONSTITUTION}

任务（按优先级）：
1. 按坐标/列索引把文本块排序拼成文章；区分标题/副标题/正文/报头/广告。正文必须是 OCR 原文拼接，禁止生成。
2. 仅在字形证据充分时做单字纠正（例如「齊爕元」→「齊燮元」）；对「{UNCERTAIN_MARK}」只做单字级替换；严禁新增句子/段落。
3. 标题取自标题块 OCR；空则留空（可用块旁短提示），禁止归纳编造标题。硬约束：输出与 OCR 字数严格一致（仅填待辨可略短）。

只返回一个 JSON 对象：
{{"articles":[{{"id":"article-1","title":"...","subtitle":"...","body":"...","direction":"{direction}"}}],"corrected_text":"整页按阅读顺序的OCR拼接全文","corrections":[{{"block_id":1,"original":"...","corrected":"...","reason":"...","confidence":0.0}}],"warnings":[]}}

OCR 文本块：
{json.dumps(blocks, ensure_ascii=False)}"""
        if hint:
            prompt = f"{prompt}\n\n{hint}"
        return prompt

    def _aggregate_whole_page_once(
        self,
        page_number: int,
        blocks: List[Dict],
        columns: List[Dict],
        page_image: str | Path | None,
        direction: str,
        hint: str = "",
    ) -> Dict:
        prompt = self._aggregate_prompt(
            page_number, blocks, columns, direction, hint=hint
        )
        if page_image and self.supports_vision:
            try:
                result = self._vision_json(page_image, prompt, max_tokens=8000)
                result.setdefault("transcription_mode", "vision")
                return self._normalize_aggregate_result(result, direction)
            except AIInsufficientBalanceError:
                raise
            except Exception:
                pass
        result = self._text_json(prompt, max_tokens=8000)
        result.setdefault("transcription_mode", "text")
        return self._normalize_aggregate_result(result, direction)

    def _aggregate_whole_page_chunked(
        self,
        page_number: int,
        blocks: List[Dict],
        columns: List[Dict],
        page_image: str | Path | None,
        direction: str,
        hint: str = "",
    ) -> Dict:
        """大页保护：按列分块调用后合并 articles / corrections。"""
        by_column: Dict[int, List[Dict]] = {}
        for block in blocks:
            by_column.setdefault(int(block.get("column_index", 0)), []).append(block)

        merged_articles: List[Dict] = []
        merged_corrections: List[Dict] = []
        warnings: List[str] = []
        corrected_parts: List[str] = []
        mode = "text"

        # 列索引升序 = 右→左阅读顺序
        for column_index in sorted(by_column.keys()):
            col_blocks = by_column[column_index]
            col_meta = [c for c in columns if c.get("column_index") == column_index]
            try:
                part = self._aggregate_whole_page_once(
                    page_number,
                    col_blocks,
                    col_meta or [{"column_index": column_index}],
                    page_image=None,  # 分块时避免重复传大图
                    direction=direction,
                    hint=hint,
                )
            except Exception as error:
                warnings.append(f"列 {column_index} 聚合失败: {error}")
                fallback_text = "\n".join(b["text"] for b in col_blocks)
                corrected_parts.append(fallback_text)
                continue
            mode = part.get("transcription_mode", mode)
            for article in part.get("articles") or []:
                article["id"] = f"c{column_index}-{article.get('id', 'article')}"
                merged_articles.append(article)
            merged_corrections.extend(part.get("corrections") or [])
            warnings.extend(part.get("warnings") or [])
            if part.get("corrected_text"):
                corrected_parts.append(part["corrected_text"])

        return self._normalize_aggregate_result(
            {
                "articles": merged_articles,
                "corrected_text": "\n\n".join(corrected_parts),
                "corrections": merged_corrections,
                "warnings": warnings
                + ["大页已按列分块聚合后合并；请复核跨列文章边界。"],
                "transcription_mode": mode,
            },
            direction,
        )

    @staticmethod
    def _normalize_aggregate_result(result: Dict, direction: str) -> Dict:
        articles = result.get("articles") or []
        normalized = []
        for index, article in enumerate(articles, 1):
            if not isinstance(article, dict):
                continue
            body = str(
                article.get("body")
                or article.get("text")
                or article.get("content")
                or ""
            ).strip()
            title = str(article.get("title") or "").strip()
            subtitle = str(article.get("subtitle") or "").strip()
            item = {
                "id": str(article.get("id") or f"article-{index}"),
                "title": title,
                "subtitle": subtitle,
                "body": body,
                "direction": str(article.get("direction") or direction),
            }
            if article.get("kind"):
                item["kind"] = str(article.get("kind"))
            if "bound" in article:
                item["bound"] = bool(article.get("bound"))
            if article.get("bind_method"):
                item["bind_method"] = str(article.get("bind_method"))
            normalized.append(item)
        result["articles"] = normalized
        result.setdefault("corrections", [])
        result.setdefault("warnings", [])
        if not result.get("corrected_text"):
            parts = []
            for article in normalized:
                if article["title"]:
                    parts.append(article["title"])
                if article["subtitle"]:
                    parts.append(article["subtitle"])
                if article["body"]:
                    parts.append(article["body"])
            result["corrected_text"] = "\n\n".join(parts)
        return result

    def summarize_document(self, text: str, instruction: str = "") -> Dict:
        prompt = f"""请分析下面这份中国历史报纸的 OCR 转录内容，并且所有面向用户的分析文字必须使用简体中文。
无论原文或用户要求使用何种语言，summary、key_points、people、organizations、places、dates、topics 和
uncertainties 中的内容都必须用简体中文表达；仅在引用原文、专有名词或无法翻译的人名地名时保留原文。
只返回包含 summary、key_points、people、organizations、places、dates、topics、uncertainties 字段的 JSON。
区分原文明确记载的事实与分析判断，不得补造信息。用户关注重点：{instruction or '整体概述'}。

报纸转录内容：
{text[:80000]}"""
        return self._text_json(prompt, max_tokens=3500)

    def answer(self, text: str, question: str) -> Dict:
        prompt = f"""Answer using only the historical newspaper transcription below. Quote short supporting passages and
identify page markers when available. State clearly when evidence is absent or OCR is uncertain. Return JSON only with
answer, evidence and uncertainties.

Question: {question}

Document:
{text[:80000]}"""
        return self._text_json(prompt, max_tokens=2500)

    def _vision_json(
        self, image_path: str | Path, prompt: str, max_tokens: int = 5000
    ) -> Dict:
        self._require_client()
        path = Path(image_path)
        media_type, encoded = self._encode_vision_image(
            path, max_dimension=2200 if "Transcribe only this crop" in prompt else 1800
        )
        prompt = f"{prompt}\nReturn json only as a single JSON object."
        if self.backend == "anthropic":
            response = self._call_provider(
                lambda: self.client.messages.create(
                    model=self.model,
                    max_tokens=max_tokens,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": media_type,
                                        "data": encoded,
                                    },
                                },
                                {"type": "text", "text": prompt},
                            ],
                        }
                    ],
                )
            )
            content = response.content[0].text
        else:
            options = {
                "model": self.vision_model or self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{media_type};base64,{encoded}"
                                },
                            },
                        ],
                    }
                ],
            }
            options["max_tokens"] = max_tokens
            if self.backend == "deepseek":
                options["response_format"] = {"type": "json_object"}
                options["extra_body"] = {"thinking": {"type": "disabled"}}
            try:
                response = self._call_provider(
                    lambda: self.client.chat.completions.create(**options)
                )
            except AIInsufficientBalanceError:
                raise
            except Exception:
                if self.backend != "deepseek":
                    raise
                options.pop("response_format", None)
                options.pop("extra_body", None)
                response = self._call_provider(
                    lambda: self.client.chat.completions.create(**options)
                )
            content = response.choices[0].message.content
        if not isinstance(content, str) or not content.strip():
            raise AIResponseError("The vision model returned an empty response")
        return self._parse_json(content, model=self.vision_model or self.model)

    def _encode_vision_image(
        self, path: Path, max_dimension: int = 2400
    ) -> tuple[str, str]:
        """Bound image dimensions/bytes before sending a page to a vision model."""
        try:
            from PIL import Image

            with Image.open(path) as image:
                image = image.convert("RGB")
                max_side = max(image.size)
                # 单字/ digram 小图：允许更大放大倍率，并用 PNG 保笔画边缘
                is_glyph_crop = max_side < 800
                scale_cap = 4.0 if is_glyph_crop else 2.0
                scale = min(scale_cap, max_dimension / max(1, max_side))
                if abs(scale - 1.0) > 0.03:
                    image = image.resize(
                        (
                            max(1, int(image.width * scale)),
                            max(1, int(image.height * scale)),
                        ),
                        Image.LANCZOS,
                    )
                buffer = io.BytesIO()
                if is_glyph_crop:
                    image.save(buffer, format="PNG", optimize=True)
                    return "image/png", base64.b64encode(buffer.getvalue()).decode(
                        "ascii"
                    )
                image.save(buffer, format="JPEG", quality=82, optimize=True)
                return "image/jpeg", base64.b64encode(buffer.getvalue()).decode("ascii")
        except Exception:
            media_type = mimetypes.guess_type(path.name)[0] or "image/png"
            return media_type, base64.b64encode(path.read_bytes()).decode("ascii")

    def _text_json(self, prompt: str, max_tokens: int) -> Dict:
        self._require_client()
        if self.backend == "anthropic":
            response = self._call_provider(
                lambda: self.client.messages.create(
                    model=self.model,
                    max_tokens=max_tokens,
                    messages=[{"role": "user", "content": prompt}],
                )
            )
            content = response.content[0].text
        else:
            response = self._call_provider(
                lambda: self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    response_format={"type": "json_object"},
                )
            )
            content = response.choices[0].message.content
        return self._parse_json(content, model=self.model)

    def _call_provider(self, request):
        try:
            return request()
        except Exception as error:
            response = getattr(error, "response", None)
            status_code = getattr(error, "status_code", None) or getattr(
                response, "status_code", None
            )
            body = getattr(error, "body", None)
            details = body.get("error", body) if isinstance(body, dict) else {}
            provider_message = (
                details.get("message", "") if isinstance(details, dict) else ""
            )
            error_code = details.get("code") if isinstance(details, dict) else None
            error_text = f"{provider_message} {error}"
            if (
                status_code == 402
                or error_code == "insufficient_balance_error"
                or "insufficient balance" in error_text.lower()
            ):
                request_id = (
                    details.get("request_id") if isinstance(details, dict) else None
                )
                request_id = request_id or getattr(error, "request_id", None)
                if not request_id:
                    match = re.search(
                        r"request[_ ]?id\s*[:=]\s*([A-Za-z0-9-]+)",
                        error_text,
                        re.IGNORECASE,
                    )
                    request_id = match.group(1) if match else None
                message = "AI 服务账户余额不足。请为当前 API 账户充值，或切换到余额充足的 AI 服务后重试。"
                if request_id:
                    message += f"请求编号：{request_id}。"
                raise AIInsufficientBalanceError(message) from error
            raise

    def _require_client(self):
        if not self.available:
            raise AIUnavailableError(
                "Configure DEEPSEEK_API_KEY, ANTHROPIC_API_KEY or OPENAI_API_KEY to enable AI stages"
            )

    def _parse_json(self, content: str, model: str | None = None) -> Dict:
        cleaned = re.sub(
            r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.IGNORECASE
        )
        try:
            result = json.loads(cleaned)
        except json.JSONDecodeError as error:
            # Vision models sometimes add a short sentence around an otherwise
            # valid JSON object even when the prompt requests JSON only.
            start, end = cleaned.find("{"), cleaned.rfind("}")
            if start < 0 or end <= start:
                raise AIResponseError(
                    f"Model did not return valid JSON: {error}"
                ) from error
            try:
                result = json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                raise AIResponseError(
                    f"Model did not return valid JSON: {error}"
                ) from error
        if not isinstance(result, dict):
            raise AIResponseError("Model response must be a JSON object")
        result["ai_backend"], result["ai_model"] = self.backend, model or self.model
        return result

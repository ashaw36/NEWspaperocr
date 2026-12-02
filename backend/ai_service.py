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

# 忠实誊录「五条宪法」+ 禁改写规则。注入所有聚合/纠错/区域转写 prompt。
# 目标：LLM 是忠实誊录员，不是编辑；不润色、不扩写。
# 〔待辨〕只允许单字级替换填空；填字 ≠ 补写内容。
UNCERTAIN_MARK = "〔待辨〕"

FAITHFULNESS_CONSTITUTION = f"""
【忠实誊录宪法——必须遵守，优先级高于通顺与美观】
1. 原图/OCR 字形证据优先于无依据编造；允许在「可能字形 + 上下文」双重线索下，仅对「{UNCERTAIN_MARK}」占位或单字级模糊残字填入最可能的单字。
2. 纠错：有字形证据（或字形+上下文双重确证）才可改正 OCR 错字；无任何依据不得乱造。
3. 忠实性优先于通顺性：禁止改写措辞、禁止语义替换、禁止润色、禁止为通顺而调整语序或分段；严禁新增句子、严禁补写整句/整段、严禁扩写。
4. 〔待辨〕填字策略（填字 ≠ 补写内容）：
   - 只允许把输入中已有的「{UNCERTAIN_MARK}」或单字级模糊残字，替换为据上下文语义 + 可能字形推断出的最可能单字；
   - 严禁借「填字 / 不留空」新增 OCR 原文中不存在的字、句、段；不得补写整句/整段、不得扩写润色；
   - 填了须在 corrections 记录（original="{UNCERTAIN_MARK}", corrected=所填字, reason=上下文低置信推断, confidence≤0.5），并写入 warnings；
   - 把握不高也尽量填该单字；仅在完全无上下文、无从推断时才保留「{UNCERTAIN_MARK}」。
5. 双向核验不可省略：输出前须自检每段文字都能与输入区域文本一一对应，不得虚增、重复回插或跨文混接。
   硬约束：输出正文（corrected_text / 各篇 body）字数必须与输入 OCR 文本字数基本一致（差异 ≤ ±20%）；超出即视为虚增，必须删回 OCR 中不存在的字句后再输出。

【硬性禁止】
- 禁止将历史措辞改成现代说法（例如「今本」→「今天」、「幾十年来」→「十幾年来」）。
- 禁止无依据改时间、数字、人名、地名、机构名、报刊名。
- 禁止整句替换或同义改写；原文不通顺、重复、有误也必须照录。
- 全文使用繁体；保留异体字、旧字形、历史用语、原文标点与原文分段。
- 旧约定「□」一律先视为待辨位置，再按上述填字策略处理。
- 禁止无上下文依据的胡乱编造。
- 填字 ≠ 补写内容：不得因「不留空」而臆造原文没有的句子或段落。

【标题】
- 标题区 OCR 若为空、明显是邻栏正文、或与 layout notes 中的「標題：…」不符，应根据 notes 提示或正文主题补全标题。
- 空标题文章须从正文语义推断合理标题（如正文讲小旅館则题「小旅館」）；确实看不出主题才允许空标题，并在 warnings 说明。
- 补标题是「归纳标题」，不是「补写正文」；正文仍须与 OCR 原文 1:1 对应。

【忠实度自检（输出 JSON 前逐条默查）】
- 有没有改写/润色原文措辞？
- 有没有无依据乱造、新增 OCR 中不存在的字句/段落（虚增）？
- 有没有漏字、漏行、漏段？
- 有没有无依据改动数字/专名/时间？
- 有没有为通顺而调序或擅自分段？
- 输出字数是否相对输入 OCR 超出 ±20%？若超出必须删回。
- 有没有该填却仍留「{UNCERTAIN_MARK}」空白（仅单字占位）？
- 有没有空标题却可从正文/notes 推断？
若「无依据乱造 / 改写润色 / 虚增补写 / 无依据改专名」为「有」，必须删回；若「该填却留空 / 可推断却空标题」为「有」，必须补上（仅单字填空或归纳标题）后再输出。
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
        prompt = f"""你是民国报刊忠实誊录员。将第 {page_number} 页已核验的区域转写组装为誊录稿。

{FAITHFULNESS_CONSTITUTION}

只使用区域转写中已有的文字；不得添加区域中不存在的内容。按 region order 与 article_id 拼栏。
对「{UNCERTAIN_MARK}」只做单字级替换填空（填字 ≠ 补写），并在 corrections/warnings 标低置信；严禁新增句子/段落；正文与 OCR 字数差异须 ≤ ±20%。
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
        prompt = f"""你是民国报刊忠实誊录员与校勘员。校对第 {page_number} 页 OCR 草稿。

{FAITHFULNESS_CONSTITUTION}

原图为最高依据，OCR 文本只是草稿。利用 region order、label、article_id 组织文章。
仅在字形证据充分（或字形+上下文双重确证）时纠正错字；「{UNCERTAIN_MARK}」只做单字级替换填空（填字 ≠ 补写）并标低置信。
禁止现代化、禁止润色改写、禁止虚增扩写；正文与 OCR 字数差异须 ≤ ±20%。只返回 JSON，含 corrected_text、articles（id, title, text）、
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
        """在确定性栏目绑定后的文章单元上做文字层誊录与单元排序。

        聚合前先用版面几何锁定标题-正文（article_id 仅兜底），LLM 不做跨组自由归并。
        ``hint`` 非空时追加到 prompt 末尾（重试兜底用）；默认空字符串保持原 prompt。
        """
        units = bind_article_units(regions_with_ordered_text, direction=direction)
        compact_units = units_for_prompt(units)
        total_chars = sum(len(str(u.get("ordered_text") or "")) for u in compact_units)
        spatial_n = sum(1 for u in units if u.get("bind_method") == "spatial")
        aid_n = sum(1 for u in units if u.get("bind_method") == "article_id")
        bind_warning = (
            f"栏目绑定：{sum(1 for u in units if u.get('bound'))}/{len(units)} 单元已锁定"
            f"（空间 {spatial_n} / article_id兜底 {aid_n}）；"
            f"未绑定 {sum(1 for u in units if not u.get('bound'))} 个（保守处理）。"
        )
        if total_chars > 60000 and compact_units:
            result = self._aggregate_by_units_chunked(
                page_number, compact_units, page_image, direction, hint=hint
            )
        else:
            result = self._aggregate_by_units_once(
                page_number, compact_units, page_image, direction, hint=hint
            )
        warnings = list(result.get("warnings") or [])
        warnings.insert(0, bind_warning)
        result["warnings"] = warnings
        result["article_units"] = compact_units
        return result

    def _aggregate_by_regions_prompt(
        self, page_number: int, units: List[Dict], direction: str, hint: str = ""
    ) -> str:
        """兼容旧测试名：输入已是绑定后的文章单元列表。"""
        return self._aggregate_by_units_prompt(
            page_number, units, direction, hint=hint
        )

    def _aggregate_by_units_prompt(
        self, page_number: int, units: List[Dict], direction: str, hint: str = ""
    ) -> str:
        prompt = f"""你是民国报刊忠实誊录员。输入是第 {page_number} 页已用【版面几何】确定性绑定好的文章单元（不是散碎片）。
页面默认阅读方向：{direction}（vertical-rtl = 栏右→左、栏内上→下；horizontal-ltr = 行上→下、行内左→右）。

⚠️ 硬约束——禁止重新配对：
1. 每个 unit 的 title_text 与 body_text 对应关系已由版面几何锁定（article_id 仅弱参考），你【不得】重新给标题换正文，也【不得】把 A 单元文字搬到 B 单元。
2. 单元内文字已按阅读顺序排好（ordered_text）：你只做忠实誊录、明显错字纠正、把「{UNCERTAIN_MARK}」填成最可能单字；可理顺栏内换行，但不得调换单元内块序，不得跨单元拼接。
3. 你的任务是：①单元内文字层处理；②把各单元按报纸阅读顺序排成 articles / corrected_text。不要做跨组「自由语义归并」。
4. bound=false 的未绑定单元：单独成篇、保守处理，宁可短篇独立并在 warnings 说明，也禁止跨单元硬拼。
5. kind 为 masthead / metadata 的报头与期号碎片：合并输出至多一篇，禁止把「一」「(二)三期星」等残片拆成独立新闻。
6. kind 为 advertisement / caption / notice 的独立栏目：单独成篇，勿并入新闻正文，也勿借用其他新闻标题。
7. 同一 title_text 全页只许出现一次；不得复制标题到另一篇。

{FAITHFULNESS_CONSTITUTION}

任务（按优先级）：
1. 每个绑定新闻单元输出一篇 article：title 用该单元 title_text（若为空可用 title_hint；仍空且 kind=article 才可从本单元正文归纳短标题——归纳标题≠补写正文）；body 只用该单元 body_text/ordered_text 中的正文，禁止混入其他单元文字。
2. 纠错与填字（填字 ≠ 补写内容）：纠正有字形证据的明显 OCR 错字；对「{UNCERTAIN_MARK}」只做单字级替换；严禁新增 OCR 中不存在的字/句/段；保留繁体、异体字、历史措辞与原文标点。
3. 单元间排序：按竖排报纸阅读顺序（栏右→左、栏内上→下）排列 articles；corrected_text 为按此顺序拼接的全文，标题单独成行写在对应正文前。
4. 硬约束：输出正文与输入 OCR 字数须基本一致（差异 ≤ ±20%），超出即虚增，必须删回；待辨标记尽量消化为单字，禁止整篇残留大量「{UNCERTAIN_MARK}」。

只返回一个 JSON 对象：
{{"articles":[{{"id":"unit-1","title":"...","subtitle":"...","body":"...","direction":"{direction}"}}],"corrected_text":"整页按阅读顺序的忠实誊录全文","corrections":[{{"unit_id":"...","original":"...","corrected":"...","reason":"...","confidence":0.0}}],"warnings":[]}}

已绑定的文章单元（按阅读顺序，勿跨单元搬字）：
{json.dumps(units, ensure_ascii=False)}"""
        if hint:
            prompt = f"{prompt}\n\n{hint}"
        return prompt

    def _aggregate_by_units_once(
        self,
        page_number: int,
        units: List[Dict],
        page_image: str | Path | None,
        direction: str,
        hint: str = "",
    ) -> Dict:
        prompt = self._aggregate_by_units_prompt(
            page_number, units, direction, hint=hint
        )
        if page_image and self.supports_vision:
            try:
                result = self._vision_json(page_image, prompt, max_tokens=8000)
                result.setdefault("transcription_mode", "vision-regions")
                return self._normalize_aggregate_result(result, direction)
            except AIInsufficientBalanceError:
                raise
            except Exception:
                pass
        result = self._text_json(prompt, max_tokens=8000)
        result.setdefault("transcription_mode", "text-regions")
        return self._normalize_aggregate_result(result, direction)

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
        """大页保护：按已绑定单元分块调用后合并（不再按散 region 自由归并）。"""
        merged_articles: List[Dict] = []
        merged_corrections: List[Dict] = []
        warnings: List[str] = []
        corrected_parts: List[str] = []
        mode = "text-regions"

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

        for batch_index, batch in enumerate(batches, 1):
            try:
                part = self._aggregate_by_units_once(
                    page_number,
                    batch,
                    page_image=None,
                    direction=direction,
                    hint=hint,
                )
            except Exception as error:
                warnings.append(f"单元批次 {batch_index} 聚合失败: {error}")
                corrected_parts.append(
                    "\n\n".join(
                        str(u.get("ordered_text") or "")
                        for u in batch
                        if u.get("ordered_text")
                    )
                )
                continue
            mode = part.get("transcription_mode", mode)
            for article in part.get("articles") or []:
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
                + ["大页已按绑定单元分块聚合后合并；标题-正文绑定未重新配对。"],
                "transcription_mode": mode,
            },
            direction,
        )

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
        prompt = f"""你是民国报刊忠实誊录员。输入是第 {page_number} 页竖排繁体民国报纸的整页 OCR 文本块（含坐标与列索引）。
阅读方向：{direction}（列右→左、列内上→下；column_index 越小越靠右）。
列带元信息（仅作阅读顺序提示，允许不完美）：
{json.dumps(columns, ensure_ascii=False)}

{FAITHFULNESS_CONSTITUTION}

任务（按优先级）：
1. 跨栏/跨区域将文本块聚合为完整文章；区分标题/副标题/正文/报头(masthead)/广告。保留换行与栏位层次。标题与正文必须配对正确。
2. 仅在字形证据充分时纠正明显 OCR 错字（例如「齊爕元」→「齊燮元」）；对「{UNCERTAIN_MARK}」只做单字级替换填空（填字 ≠ 补写）并标低置信；严禁新增句子/段落；保留繁体、历史措辞与人名地名。
3. 定标题：空标题须从正文语义归纳（不是补写正文）；按报纸阅读顺序排列文章；禁止润色、禁止语义替换、禁止虚增扩写。硬约束：输出与 OCR 字数差异 ≤ ±20%。

只返回一个 JSON 对象：
{{"articles":[{{"id":"article-1","title":"...","subtitle":"...","body":"...","direction":"{direction}"}}],"corrected_text":"整页按阅读顺序的忠实誊录全文","corrections":[{{"block_id":1,"original":"...","corrected":"...","reason":"...","confidence":0.0}}],"warnings":[]}}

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
            normalized.append(
                {
                    "id": str(article.get("id") or f"article-{index}"),
                    "title": title,
                    "subtitle": subtitle,
                    "body": body,
                    "direction": str(article.get("direction") or direction),
                }
            )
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

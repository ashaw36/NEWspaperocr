"""Stateful, reviewable newspaper recognition workflow."""

from __future__ import annotations

import inspect
import json
import traceback
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable, Dict, List

import cv2

from aggregation_quality import OK_THRESHOLD, score_aggregation
from ai_service import AIService, UNCERTAIN_MARK
from collation_report import write_collation_report
from column_segmenter import segment_columns
from correction import apply_page_correction, get_corrector
from coverage import build_region_index, check_coverage, mark_transcribed
from failure_gate import evaluate_region
from glyph_arbiter import GlyphArbiter, majority_vote
from image_io import read_image, write_image
from layout_engine import LayoutEngine, title_hint_from_notes
from ocr_engine import OCREngine, assess_quality, prepare_crop_for_ocr
from pdf_processor import PDFProcessor
from qwen_ocr import QwenColumnOCR, columnwise_qwen_enabled
from task_store import TaskStore, utc_now
from transcript_text import choose_transcript_text
from transcription_agent import TranscriptionAgent

# LLM 聚合非确定性兜底：最多重试次数（含首次）。
AGGREGATE_MAX_ATTEMPTS = 3
AGGREGATE_RETRY_HINT = (
    "上次聚合质量不佳：标题-正文对应关系已由版面几何锁定，禁止重新配对或跨单元搬字；"
    "请严格按已绑定单元输出，单元间按右→左、栏内上→下排序；"
    "标题应为完整短语，避免截取以「之」「、」「，」等结尾的悬空片段，"
    "空标题仅可从【本单元】正文/title_hint 归纳（勿补写正文、勿借用他单元文字）；"
    "〔待辨〕只替换为最可能单字并标低置信（填字≠补写），严禁新增句子/段落；"
    "正文须与本单元 OCR 原文 1:1 对应，字数差异 ≤ ±20%，禁止虚增扩写；"
    "正文应连贯成段而非单字碎片。"
)


def _rebuild_with_spaces(original: str, compact_new: str) -> str:
    """把紧凑仲裁结果写回原串，尽量保留空白位置。"""
    chars = list(compact_new or "")
    out: List[str] = []
    i = 0
    for ch in original or "":
        if ch.isspace():
            out.append(ch)
            continue
        if i < len(chars):
            out.append(chars[i])
            i += 1
        else:
            break
    if i < len(chars):
        out.extend(chars[i:])
    return "".join(out)


class WorkflowStateError(RuntimeError):
    pass


class DocumentWorkflow:
    def __init__(self, store: TaskStore, ocr: OCREngine, ai: AIService):
        self.store, self.ocr, self.ai = store, ocr, ai
        self.layout = LayoutEngine()
        self._qwen_ocr: QwenColumnOCR | None = None

    def _get_qwen_ocr(self) -> QwenColumnOCR | None:
        """懒加载列级 qwen-vl-ocr；不可用时返回 None。"""
        if self._qwen_ocr is not None:
            return self._qwen_ocr if self._qwen_ocr.available else None
        try:
            engine = QwenColumnOCR()
        except Exception:
            return None
        self._qwen_ocr = engine
        return engine if engine.available else None

    def analyze_layout(
        self, task_id: str, max_pages_override: int | None = None
    ) -> None:
        try:
            task = self.store.load(task_id)
            task.update(status="layout_running", stage="layout", error=None)
            self.store.save(task)
            task_dir = self.store.task_dir(task_id)
            processor = PDFProcessor(dpi=int(task["options"].get("dpi", 180)))
            document_page_count = processor.page_count(task["source_path"])
            requested_limit = max_pages_override or task["options"].get("max_pages")
            if requested_limit is None and not task["options"].get("layout_expanded"):
                requested_limit = 1
            pages = processor.render_document(
                task["source_path"],
                task_dir / "pages",
                max_pages=requested_limit or None,
            )
            task["document_page_count"] = document_page_count
            task["progress"] = {
                "current": 0,
                "total": len(pages),
                "message": "正在分析页面结构",
            }
            self.store.save(task)

            existing_pages = {
                page["page_number"]: page for page in task.get("pages", [])
            }
            planned = []
            warnings = []
            use_ai = bool(task["options"].get("ai_layout", True)) and getattr(
                self.ai, "supports_vision", False
            )
            layout_ai_success = 0
            layout_ai_failed = 0
            for index, page in enumerate(pages, 1):
                image = read_image(page["path"])
                prior_layout = existing_pages.get(page["page_number"], {}).get("layout")
                proposal = prior_layout or self.layout.propose(
                    image, page["page_number"]
                )
                if use_ai and (
                    prior_layout is None
                    or prior_layout.get("source") != "user-reviewed"
                ):
                    try:
                        enriched = self.ai.enrich_layout(page["path"], proposal)
                        enriched["regions"] = self.layout.normalize_regions(
                            enriched.get("regions", proposal["regions"])
                        )
                        enriched["regions"] = self.layout.refine_title_bboxes(
                            enriched["regions"], image
                        )
                        proposal = enriched
                        proposal["source"] = "ai+computer-vision"
                        layout_ai_success += 1
                    except Exception as error:
                        layout_ai_failed += 1
                        warnings.append(
                            f"Page {page['page_number']} AI layout review failed: {error}"
                        )
                page_record = {
                    "page_number": page["page_number"],
                    "width": page["width"],
                    "height": page["height"],
                    "image_url": f"/api/tasks/{task_id}/pages/{page['page_number']}/image",
                    "layout": proposal,
                }
                planned.append(page_record)
                task["pages"] = planned
                task["progress"] = {
                    "current": index,
                    "total": len(pages),
                    "message": f"已分析第 {index}/{len(pages)} 页",
                }
                self.store.save(task)

            task.update(
                pages=planned,
                status="awaiting_layout_review",
                stage="layout",
                confirmed=False,
                warnings=warnings,
                progress={
                    "current": len(pages),
                    "total": len(pages),
                    "message": "请检查并确认 OCR 窗口",
                },
            )
            task["layout_quality"] = {
                "mode": (
                    "vision-reviewed"
                    if layout_ai_success
                    else "computer-vision-fallback"
                ),
                "vision_succeeded": layout_ai_success,
                "vision_failed": layout_ai_failed,
            }
            if max_pages_override:
                task["options"]["layout_expanded"] = True
            self.store.save(task)
        except Exception as error:
            self._fail(task_id, "layout", error)

    def expand_layout(self, task_id: str) -> None:
        task = self.store.load(task_id)
        if task.get("status") in {
            "layout_running",
            "ocr_running",
            "correction_running",
        }:
            raise WorkflowStateError("The task is currently running")
        total = int(task.get("document_page_count") or 1)
        task["options"]["layout_expanded"] = True
        task["options"]["layout_target_pages"] = total
        return self.store.save(task)

    def save_layout(self, task_id: str, page_updates: List[Dict]) -> Dict:
        task = self.store.load(task_id)
        if task["status"] in {"layout_running", "ocr_running", "correction_running"}:
            raise WorkflowStateError("The task is currently running")
        updates = {int(page["page_number"]): page for page in page_updates}
        for page in task.get("pages", []):
            incoming = updates.get(page["page_number"])
            if not incoming:
                continue
            page["layout"]["regions"] = self.layout.normalize_regions(
                incoming.get("regions", [])
            )
            page["layout"]["source"] = "user-reviewed"
        task.update(
            status="awaiting_layout_review", stage="layout", confirmed=False, error=None
        )
        return self.store.save(task)

    def queue_ocr(self, task_id: str, page_numbers: List[int] | None = None) -> Dict:
        task = self.store.load(task_id)
        if not task.get("pages"):
            raise WorkflowStateError("Layout analysis is not complete")
        if task["status"] in {"layout_running", "ocr_running", "correction_running"}:
            raise WorkflowStateError("The task is currently running")
        available = {page["page_number"] for page in task["pages"]}
        requested = sorted(set(page_numbers or available))
        if not requested or not set(requested).issubset(available):
            raise WorkflowStateError("OCR page selection is invalid")
        ocr_mode = task.get("options", {}).get("ocr_mode", "regions")
        task.update(
            status="ocr_queued",
            stage="ocr",
            confirmed=True,
            error=None,
            ocr_request={"page_numbers": requested, "ocr_mode": ocr_mode},
        )
        return self.store.save(task)

    def run_ocr(self, task_id: str, page_numbers: List[int] | None = None) -> None:
        task = self.store.load(task_id)
        ocr_mode = task.get("options", {}).get("ocr_mode", "regions")
        if ocr_mode == "columnwise":
            return self.run_columnwise_ocr(task_id, page_numbers)
        if ocr_mode == "wholepage":
            return self.run_wholepage_ocr(task_id, page_numbers)
        try:
            task = self.store.load(task_id)
            requested = sorted(
                set(
                    page_numbers
                    or task.get("ocr_request", {}).get("page_numbers")
                    or [page["page_number"] for page in task["pages"]]
                )
            )
            selected_pages = [
                page for page in task["pages"] if page["page_number"] in requested
            ]
            task.update(status="ocr_running", stage="ocr", error=None)
            regions_total = sum(
                1
                for page in selected_pages
                for region in page["layout"]["regions"]
                if region["label"] != "ignore"
            )
            task["progress"] = {
                "current": 0,
                "total": regions_total,
                "message": "正在识别已确认的 OCR 窗口",
            }
            self.store.save(task)

            result_path = self.store.task_dir(task_id) / "ocr.json"
            previous = (
                self._read_json(task_id, "ocr.json")
                if result_path.exists()
                else {"pages": []}
            )
            page_results = {
                page["page_number"]: page for page in previous.get("pages", [])
            }
            completed = 0
            crops_dir = self.store.task_dir(task_id) / "crops"
            crops_dir.mkdir(exist_ok=True)
            for page in selected_pages:
                image_path = (
                    self.store.task_dir(task_id)
                    / "pages"
                    / f"page_{page['page_number']:03d}.png"
                )
                image = read_image(image_path)
                if image is None:
                    raise RuntimeError(
                        f"Cannot load rendered page {page['page_number']}"
                    )
                page_regions = []
                for region in sorted(
                    page["layout"]["regions"], key=lambda item: item["order"]
                ):
                    if region["label"] == "ignore":
                        continue
                    crop, pixel_box = self._crop(image, region["bbox"])
                    prepared = prepare_crop_for_ocr(crop, region["direction"])
                    crop_path = (
                        crops_dir / f"p{page['page_number']:03d}_{region['id']}.png"
                    )
                    if not write_image(crop_path, crop):
                        raise RuntimeError(f"Cannot save OCR crop: {crop_path.name}")
                    recognition = self.ocr.recognize(prepared, region["direction"])
                    visual = None
                    vision_error = None
                    if getattr(self.ai, "supports_vision", False) and hasattr(
                        self.ai, "transcribe_region"
                    ):
                        try:
                            visual = self.ai.transcribe_region(
                                crop_path, region, page["page_number"]
                            )
                        except Exception as error:
                            vision_error = str(error)
                    visual_text = visual["text"] if visual else ""
                    chosen_text = (
                        visual_text if visual_text else recognition["full_text"]
                    )
                    disagreements = (
                        self._texts_disagree(visual_text, recognition["full_text"])
                        if visual_text
                        else False
                    )
                    quality = recognition.get(
                        "quality",
                        {
                            "status": "unknown",
                            "score": recognition["confidence"],
                            "flags": [],
                        },
                    )
                    if visual and visual.get("text"):
                        visual_confidence = float(visual.get("confidence") or 0)
                        quality = {
                            "status": (
                                "needs_review"
                                if visual.get("uncertain") or disagreements
                                else ("check" if visual_confidence < 0.75 else "pass")
                            ),
                            "score": round(visual_confidence, 4),
                            "flags": (
                                ["vision-uncertain"] if visual.get("uncertain") else []
                            )
                            + (["ocr-disagreement"] if disagreements else []),
                        }
                    page_regions.append(
                        {
                            "region_id": region["id"],
                            "order": region["order"],
                            "label": region["label"],
                            "article_id": region["article_id"],
                            "direction": region["direction"],
                            "bbox": region["bbox"],
                            "pixel_bbox": pixel_box,
                            "raw_text": recognition["full_text"],
                            "visual_text": visual["text"] if visual else "",
                            "final_region_text": chosen_text,
                            "visual_confidence": (
                                visual.get("confidence") if visual else None
                            ),
                            "visual_uncertain": (
                                visual.get("uncertain", "") if visual else ""
                            ),
                            "vision_error": vision_error,
                            "confidence": recognition["confidence"],
                            "quality": quality,
                            "text_blocks": recognition["text_blocks"],
                            "crop_url": f"/api/tasks/{task_id}/crops/{crop_path.name}",
                        }
                    )
                    completed += 1
                    task["progress"] = {
                        "current": completed,
                        "total": regions_total,
                        "message": f"正在识别第 {page['page_number']} 页窗口 {region['order']}",
                    }
                    self.store.save(task)
                page_text = "\n\n".join(
                    item["raw_text"] for item in page_regions if item["raw_text"]
                )
                visual_page_text = "\n\n".join(
                    item["final_region_text"]
                    for item in sorted(page_regions, key=lambda item: item["order"])
                    if item["final_region_text"]
                )
                page_results[page["page_number"]] = {
                    "page_number": page["page_number"],
                    "regions": page_regions,
                    "raw_text": page_text,
                    "visual_text": visual_page_text,
                }
                result = self._save_ocr_result(task_id, list(page_results.values()))
                task["ocr"] = {
                    "pages": len(result["pages"]),
                    "regions": sum(len(item["regions"]) for item in result["pages"]),
                    "completed_pages": [
                        item["page_number"] for item in result["pages"]
                    ],
                    "requested_pages": requested,
                    "result_url": f"/api/tasks/{task_id}/ocr",
                }
                self.store.save(task)

            result = self._save_ocr_result(task_id, list(page_results.values()))
            visual_regions = sum(
                1
                for page in result["pages"]
                for region in page["regions"]
                if region.get("visual_text")
            )
            vision_failures = sum(
                1
                for page in result["pages"]
                for region in page["regions"]
                if region.get("vision_error")
            )
            task.update(
                status="ocr_ready",
                stage="ocr",
                ocr={
                    "pages": len(result["pages"]),
                    "regions": sum(len(item["regions"]) for item in result["pages"]),
                    "completed_pages": [
                        item["page_number"] for item in result["pages"]
                    ],
                    "requested_pages": requested,
                    "result_url": f"/api/tasks/{task_id}/ocr",
                },
                recognition_quality={
                    "vision_regions": visual_regions,
                    "vision_failures": vision_failures,
                    "mode": (
                        "vision-primary-with-local-crosscheck"
                        if visual_regions
                        else "local-ocr-fallback"
                    ),
                },
                progress={
                    "current": regions_total,
                    "total": regions_total,
                    "message": "识别完成，可查看视觉转录与本地 OCR 对照",
                },
            )
            self.store.save(task)
        except Exception as error:
            self._fail(task_id, "ocr", error)

    def run_wholepage_ocr(
        self, task_id: str, page_numbers: List[int] | None = None
    ) -> None:
        """整页 OCR + 视觉版面映射（或投影分栏回退）+ AI 文章聚合。"""
        try:
            task = self.store.load(task_id)
            requested = sorted(
                set(
                    page_numbers
                    or task.get("ocr_request", {}).get("page_numbers")
                    or [page["page_number"] for page in task["pages"]]
                )
            )
            selected_pages = [
                page for page in task["pages"] if page["page_number"] in requested
            ]
            direction = task.get("options", {}).get("reading_direction") or (
                selected_pages[0]
                .get("layout", {})
                .get("reading_direction", "vertical-rtl")
                if selected_pages
                else "vertical-rtl"
            )
            task["options"]["mode"] = "wholepage"
            task.update(status="ocr_running", stage="ocr", error=None)
            task["progress"] = {
                "current": 0,
                "total": len(selected_pages),
                "message": "正在进行整页识别",
            }
            self.store.save(task)

            result_path = self.store.task_dir(task_id) / "ocr.json"
            previous = (
                self._read_json(task_id, "ocr.json")
                if result_path.exists()
                else {"pages": []}
            )
            page_results = {
                page["page_number"]: page for page in previous.get("pages", [])
            }
            corrected_path = self.store.task_dir(task_id) / "corrected.json"
            previous_corrected = (
                self._read_json(task_id, "corrected.json")
                if corrected_path.exists()
                else {"pages": []}
            )
            corrected_by_page = {
                page["page_number"]: page
                for page in previous_corrected.get("pages", [])
            }
            ai_aggregated = 0
            layout_mapped_pages = 0

            for index, page in enumerate(selected_pages, 1):
                image_path = (
                    self.store.task_dir(task_id)
                    / "pages"
                    / f"page_{page['page_number']:03d}.png"
                )
                image = read_image(image_path)
                if image is None:
                    raise RuntimeError(
                        f"Cannot load rendered page {page['page_number']}"
                    )

                page_direction = (
                    page.get("layout", {}).get("reading_direction") or direction
                )
                recognition = self.ocr.recognize_whole_page(image, page_direction)
                blocks = recognition["blocks"]
                page_h, page_w = image.shape[:2]
                layout_regions = list((page.get("layout") or {}).get("regions") or [])

                columns: List[Dict] = []
                structure_source = "columns"
                if layout_regions:
                    mapped_regions = self._map_blocks_to_layout_regions(
                        blocks, layout_regions, page_w, page_h, page_direction
                    )
                    structure_source = "layout-regions"
                    layout_mapped_pages += 1
                else:
                    columns = segment_columns(image, blocks, page_direction)
                    mapped_regions = self._regions_from_columns(
                        blocks, columns, page_direction, page["page_number"]
                    )

                ordered_raw = (
                    "\n\n".join(
                        region["raw_text"]
                        for region in mapped_regions
                        if region.get("raw_text")
                    )
                    or recognition["full_text"]
                )

                page_record = {
                    "page_number": page["page_number"],
                    "blocks": blocks,
                    "columns": columns,
                    "structure_source": structure_source,
                    "raw_text": ordered_raw,
                    "confidence": recognition["confidence"],
                    "quality": recognition.get("quality"),
                    "regions": mapped_regions,
                }
                page_results[page["page_number"]] = page_record

                if self.ai.available:
                    try:
                        if structure_source == "layout-regions":
                            aggregated = self._aggregate_with_retry(
                                self.ai.aggregate_by_regions,
                                page["page_number"],
                                mapped_regions,
                                page_image=image_path,
                                direction=page_direction,
                            )
                        else:
                            aggregated = self._aggregate_with_retry(
                                self.ai.aggregate_whole_page,
                                page["page_number"],
                                blocks,
                                columns,
                                page_image=image_path,
                                direction=page_direction,
                            )
                        aggregated["page_number"] = page["page_number"]
                        corrected_by_page[page["page_number"]] = (
                            self._apply_pluggable_correction(task, aggregated)
                        )
                        ai_aggregated += 1
                    except Exception as error:
                        task.setdefault("warnings", [])
                        if isinstance(task["warnings"], list):
                            task["warnings"].append(
                                f"第 {page['page_number']} 页 AI 聚合失败，已保留整页原文: {error}"
                            )

                result = self._save_ocr_result(task_id, list(page_results.values()))
                if corrected_by_page:
                    self._save_corrected_result(
                        task_id, list(corrected_by_page.values()), result
                    )

                task["ocr"] = {
                    "pages": len(result["pages"]),
                    "regions": sum(
                        len(item.get("regions") or []) for item in result["pages"]
                    ),
                    "blocks": sum(
                        len(item.get("blocks") or []) for item in result["pages"]
                    ),
                    "completed_pages": [
                        item["page_number"] for item in result["pages"]
                    ],
                    "requested_pages": requested,
                    "result_url": f"/api/tasks/{task_id}/ocr",
                    "mode": "wholepage",
                }
                task["progress"] = {
                    "current": index,
                    "total": len(selected_pages),
                    "message": f"已完成整页识别 {index}/{len(selected_pages)} 页",
                }
                self.store.save(task)

            result = self._save_ocr_result(task_id, list(page_results.values()))
            if corrected_by_page:
                corrected = self._save_corrected_result(
                    task_id, list(corrected_by_page.values()), result
                )
                task["correction"] = {
                    "completed_pages": [
                        page["page_number"] for page in corrected["pages"]
                    ],
                    "result_url": f"/api/tasks/{task_id}/correction",
                }

            if ai_aggregated and layout_mapped_pages:
                quality_mode = "wholepage+layout-regions+ai"
            elif ai_aggregated:
                quality_mode = "wholepage+ai-aggregate"
            elif layout_mapped_pages:
                quality_mode = "wholepage+layout-regions"
            else:
                quality_mode = "wholepage-raw"

            task.update(
                status="ocr_ready",
                stage="ocr",
                ocr={
                    "pages": len(result["pages"]),
                    "regions": sum(
                        len(item.get("regions") or []) for item in result["pages"]
                    ),
                    "blocks": sum(
                        len(item.get("blocks") or []) for item in result["pages"]
                    ),
                    "completed_pages": [
                        item["page_number"] for item in result["pages"]
                    ],
                    "requested_pages": requested,
                    "result_url": f"/api/tasks/{task_id}/ocr",
                    "mode": "wholepage",
                },
                recognition_quality={
                    "mode": quality_mode,
                    "ai_aggregated_pages": ai_aggregated,
                    "layout_mapped_pages": layout_mapped_pages,
                },
                progress={
                    "current": len(selected_pages),
                    "total": len(selected_pages),
                    "message": (
                        "整页识别与 AI 文章聚合完成"
                        if ai_aggregated
                        else "整页识别完成（未配置 AI，已输出全覆盖原文）"
                    ),
                },
            )
            self.store.save(task)
        except Exception as error:
            self._fail(task_id, "ocr", error)

    def run_columnwise_ocr(
        self, task_id: str, page_numbers: List[int] | None = None
    ) -> None:
        """逐列/逐区 OCR：按视觉 region bbox 裁剪后单独识别，保证栏内阅读顺序。

        竖排繁体默认优先 qwen-vl-ocr 列级转写（COLUMNWISE_OCR_ENGINE=auto|qwen），
        失败回退 RapidOCR/PaddleOCR；视觉仅提供 region 边界。无 layout regions 时回退整页路径。
        禁止整页调用 qwen（百炼内容审核会拦截）。
        """
        try:
            task = self.store.load(task_id)
            requested = sorted(
                set(
                    page_numbers
                    or task.get("ocr_request", {}).get("page_numbers")
                    or [page["page_number"] for page in task["pages"]]
                )
            )
            selected_pages = [
                page for page in task["pages"] if page["page_number"] in requested
            ]
            direction = task.get("options", {}).get("reading_direction") or (
                selected_pages[0]
                .get("layout", {})
                .get("reading_direction", "vertical-rtl")
                if selected_pages
                else "vertical-rtl"
            )
            task["options"]["mode"] = "columnwise"
            task.update(status="ocr_running", stage="ocr", error=None)
            task["progress"] = {
                "current": 0,
                "total": len(selected_pages),
                "message": "正在进行逐列旋转识别",
            }
            self.store.save(task)

            result_path = self.store.task_dir(task_id) / "ocr.json"
            previous = (
                self._read_json(task_id, "ocr.json")
                if result_path.exists()
                else {"pages": []}
            )
            page_results = {
                page["page_number"]: page for page in previous.get("pages", [])
            }
            corrected_path = self.store.task_dir(task_id) / "corrected.json"
            previous_corrected = (
                self._read_json(task_id, "corrected.json")
                if corrected_path.exists()
                else {"pages": []}
            )
            corrected_by_page = {
                page["page_number"]: page
                for page in previous_corrected.get("pages", [])
            }
            ai_aggregated = 0
            columnwise_pages = 0
            fallback_pages = 0
            crops_dir = self.store.task_dir(task_id) / "crops"
            crops_dir.mkdir(exist_ok=True)

            for index, page in enumerate(selected_pages, 1):
                image_path = (
                    self.store.task_dir(task_id)
                    / "pages"
                    / f"page_{page['page_number']:03d}.png"
                )
                image = read_image(image_path)
                if image is None:
                    raise RuntimeError(
                        f"Cannot load rendered page {page['page_number']}"
                    )

                page_direction = (
                    page.get("layout", {}).get("reading_direction") or direction
                )
                layout_regions = [
                    region
                    for region in list((page.get("layout") or {}).get("regions") or [])
                    if region.get("label") != "ignore"
                ]

                if not layout_regions:
                    # 无视觉分区：回退整页 OCR + 投影分栏
                    fallback_pages += 1
                    recognition = self.ocr.recognize_whole_page(image, page_direction)
                    blocks = recognition["blocks"]
                    columns = segment_columns(image, blocks, page_direction)
                    mapped_regions = self._regions_from_columns(
                        blocks, columns, page_direction, page["page_number"]
                    )
                    ordered_raw = (
                        "\n\n".join(
                            region["raw_text"]
                            for region in mapped_regions
                            if region.get("raw_text")
                        )
                        or recognition["full_text"]
                    )
                    structure_source = "columns"
                    page_record = {
                        "page_number": page["page_number"],
                        "blocks": blocks,
                        "columns": columns,
                        "structure_source": structure_source,
                        "raw_text": ordered_raw,
                        "confidence": recognition["confidence"],
                        "quality": recognition.get("quality"),
                        "regions": mapped_regions,
                    }
                    if self.ai.available:
                        try:
                            aggregated = self._aggregate_with_retry(
                                self.ai.aggregate_whole_page,
                                page["page_number"],
                                blocks,
                                columns,
                                page_image=image_path,
                                direction=page_direction,
                            )
                            aggregated["page_number"] = page["page_number"]
                            corrected_by_page[page["page_number"]] = (
                                self._apply_pluggable_correction(task, aggregated)
                            )
                            ai_aggregated += 1
                        except Exception as error:
                            task.setdefault("warnings", [])
                            if isinstance(task["warnings"], list):
                                task["warnings"].append(
                                    f"第 {page['page_number']} 页 AI 聚合失败，已保留整页原文: {error}"
                                )
                else:
                    columnwise_pages += 1
                    mapped_regions = self._ocr_regions_columnwise(
                        image,
                        layout_regions,
                        page_direction,
                        crops_dir,
                        task_id,
                        page["page_number"],
                    )
                    coverage = self._attach_coverage_index(
                        page["page_number"], mapped_regions
                    )
                    coverage_warnings = list(
                        (coverage.get("check") or {}).get("warnings") or []
                    )
                    if coverage_warnings:
                        task.setdefault("warnings", [])
                        if isinstance(task["warnings"], list):
                            task["warnings"].extend(coverage_warnings)
                    blocks = [
                        block
                        for region in mapped_regions
                        for block in (region.get("text_blocks") or [])
                    ]
                    for block_id, block in enumerate(blocks, 1):
                        block["block_id"] = block_id
                        block["reading_order"] = block_id
                    ordered_raw = "\n\n".join(
                        region["raw_text"]
                        for region in mapped_regions
                        if region.get("raw_text")
                    )
                    confidences = [
                        float(region.get("confidence") or 0)
                        for region in mapped_regions
                        if region.get("text_blocks")
                    ]
                    page_confidence = (
                        sum(confidences) / len(confidences) if confidences else 0.0
                    )
                    page_record = {
                        "page_number": page["page_number"],
                        "blocks": blocks,
                        "columns": [],
                        "structure_source": "columnwise-regions",
                        "raw_text": ordered_raw,
                        "confidence": page_confidence,
                        "quality": assess_quality(
                            ordered_raw, page_confidence, len(blocks)
                        ),
                        "regions": mapped_regions,
                        "coverage_index": coverage,
                    }
                    if self.ai.available:
                        try:
                            aggregated = self._run_transcription_agent(
                                task=task,
                                task_id=task_id,
                                page_number=page["page_number"],
                                mapped_regions=mapped_regions,
                                coverage=coverage,
                                page_image=image_path,
                                direction=page_direction,
                            )
                            aggregated["page_number"] = page["page_number"]
                            corrected_by_page[page["page_number"]] = (
                                self._apply_pluggable_correction(task, aggregated)
                            )
                            ai_aggregated += 1
                        except Exception as error:
                            task.setdefault("warnings", [])
                            if isinstance(task["warnings"], list):
                                task["warnings"].append(
                                    f"第 {page['page_number']} 页 AI 聚合失败，已保留逐列原文: {error}"
                                )

                page_results[page["page_number"]] = page_record
                result = self._save_ocr_result(task_id, list(page_results.values()))
                if corrected_by_page:
                    self._save_corrected_result(
                        task_id, list(corrected_by_page.values()), result
                    )

                task["ocr"] = {
                    "pages": len(result["pages"]),
                    "regions": sum(
                        len(item.get("regions") or []) for item in result["pages"]
                    ),
                    "blocks": sum(
                        len(item.get("blocks") or []) for item in result["pages"]
                    ),
                    "completed_pages": [
                        item["page_number"] for item in result["pages"]
                    ],
                    "requested_pages": requested,
                    "result_url": f"/api/tasks/{task_id}/ocr",
                    "mode": "columnwise",
                }
                task["progress"] = {
                    "current": index,
                    "total": len(selected_pages),
                    "message": f"已完成逐列识别 {index}/{len(selected_pages)} 页",
                }
                self.store.save(task)

            result = self._save_ocr_result(task_id, list(page_results.values()))
            if corrected_by_page:
                corrected = self._save_corrected_result(
                    task_id, list(corrected_by_page.values()), result
                )
                task["correction"] = {
                    "completed_pages": [
                        page["page_number"] for page in corrected["pages"]
                    ],
                    "result_url": f"/api/tasks/{task_id}/correction",
                }

            if ai_aggregated and columnwise_pages:
                quality_mode = "columnwise+layout-regions+ai"
            elif columnwise_pages:
                quality_mode = "columnwise+layout-regions"
            elif ai_aggregated:
                quality_mode = "columnwise-fallback+ai-aggregate"
            else:
                quality_mode = "columnwise-fallback-raw"

            task.update(
                status="ocr_ready",
                stage="ocr",
                ocr={
                    "pages": len(result["pages"]),
                    "regions": sum(
                        len(item.get("regions") or []) for item in result["pages"]
                    ),
                    "blocks": sum(
                        len(item.get("blocks") or []) for item in result["pages"]
                    ),
                    "completed_pages": [
                        item["page_number"] for item in result["pages"]
                    ],
                    "requested_pages": requested,
                    "result_url": f"/api/tasks/{task_id}/ocr",
                    "mode": "columnwise",
                },
                recognition_quality={
                    "mode": quality_mode,
                    "ai_aggregated_pages": ai_aggregated,
                    "columnwise_pages": columnwise_pages,
                    "fallback_pages": fallback_pages,
                },
                progress={
                    "current": len(selected_pages),
                    "total": len(selected_pages),
                    "message": (
                        "逐列识别与 AI 文章聚合完成"
                        if ai_aggregated
                        else "逐列识别完成（未配置 AI，已输出栏内有序原文）"
                    ),
                },
            )
            self.store.save(task)
        except Exception as error:
            self._fail(task_id, "ocr", error)

    def _ocr_regions_columnwise(
        self,
        image,
        layout_regions: List[Dict],
        page_direction: str,
        crops_dir: Path,
        task_id: str,
        page_number: int,
    ) -> List[Dict]:
        """对每个视觉 region 单独裁剪 OCR。

        竖排优先 qwen-vl-ocr 列级转写（不旋转原 crop）；失败或未启用时回退本地引擎
        （prepare_crop_for_ocr 旋转 + RapidOCR/PaddleOCR），可选多引擎交叉与字形仲裁。
        标题区若裁偏到邻栏正文，会按 notes/几何做有限次右移重裁自检。
        """
        arbiter = GlyphArbiter(self.ai) if getattr(self, "ai", None) else None
        prefer_qwen = columnwise_qwen_enabled(page_direction)
        qwen = self._get_qwen_ocr() if prefer_qwen else None
        column_pitch = self._estimate_column_pitch(layout_regions)
        mapped: List[Dict] = []
        for index, region in enumerate(
            sorted(layout_regions, key=lambda item: int(item.get("order") or 0)), 1
        ):
            region_id = str(region.get("id") or f"r{index}")
            direction = region.get("direction") or page_direction
            label = region.get("label") or "body"
            notes = str(region.get("notes") or "")
            title_hint = title_hint_from_notes(notes)
            bbox = dict(region.get("bbox") or {})
            pad_ratio = 0.012 if label in {"title", "subtitle"} else 0.003
            crop, pixel_box = self._crop(image, bbox, pad_ratio=pad_ratio)
            (
                crop,
                pixel_box,
                bbox,
                recognition,
                used_qwen,
                prepared,
                qwen_error,
            ) = self._recognize_region_crop(
                image=image,
                crop=crop,
                pixel_box=pixel_box,
                bbox=bbox,
                direction=direction,
                label=label,
                title_hint=title_hint,
                column_pitch=column_pitch,
                pad_ratio=pad_ratio,
                qwen=qwen,
                prefer_qwen=prefer_qwen,
            )
            crop_path = crops_dir / f"p{page_number:03d}_{region_id}.png"
            write_image(crop_path, crop)
            ink_ratio = self._ink_ratio(crop)
            has_ink = ink_ratio >= 0.004

            # qwen 未旋转：页坐标直接平移；本地竖排仍需撤销 90°CW。
            map_direction = "horizontal-ltr" if used_qwen else direction
            page_blocks = self._map_crop_blocks_to_page(
                recognition.get("text_blocks") or [], pixel_box, map_direction
            )
            for reading_index, block in enumerate(page_blocks, 1):
                block["region_id"] = region_id
                block["region_reading_order"] = reading_index
            text = recognition.get("full_text") or ""
            # 标题裁仍偏时：用 layout notes 中的標題提示兜底，避免标题整段丢失。
            if (
                label in {"title", "subtitle"}
                and title_hint
                and self._title_ocr_looks_wrong(text, title_hint)
            ):
                text = title_hint
                recognition = dict(recognition)
                recognition["full_text"] = title_hint
                recognition["title_hint_fallback"] = True
                page_blocks = [
                    {
                        "text": title_hint,
                        "confidence": 0.35,
                        "region_id": region_id,
                        "region_reading_order": 1,
                    }
                ]
            conflicts = list(recognition.get("conflicts") or [])
            arbitrations: List[Dict] = []
            if (
                not used_qwen
                and conflicts
                and arbiter is not None
                and prepared is not None
            ):
                text, arbitrations = self._apply_glyph_arbitration(
                    prepared,
                    text,
                    conflicts,
                    arbiter,
                    primary_confidence=float(recognition.get("confidence") or 0.0),
                    secondary_confidence=float(
                        recognition.get("secondary_confidence") or 0.0
                    ),
                )
            # P1 FailureGate：A 大段失败 / B 单字可疑（形近无视置信度）
            gate = evaluate_region(
                text,
                has_ink=has_ink,
                confidence=recognition.get("confidence") or 0.0,
                blocks=recognition.get("text_blocks") or [],
                conflicts=conflicts,
                label=label,
            )
            # B：形近强制 + 引擎真字框仲裁（qwen 主结果跳过，避免对干净文本二次扰动）
            if (
                not used_qwen
                and prepared is not None
                and arbiter is not None
                and arbiter.available
            ):
                text, char_arbs = self._apply_char_glyph_arbitration(
                    prepared,
                    text,
                    recognition.get("text_blocks") or [],
                    arbiter,
                    direction=direction,
                )
                if char_arbs:
                    arbitrations = list(arbitrations) + char_arbs
            empty_reason = None
            if not str(text or "").strip():
                if has_ink:
                    empty_reason = (
                        f"区域 {region_id}(label={label}) 裁切有墨迹"
                        f"（ink_ratio={ink_ratio:.4f}）但 OCR 无字"
                    )
                else:
                    empty_reason = (
                        f"区域 {region_id}(label={label}) 裁切无墨迹，确认为空区"
                    )
            quality = dict(recognition.get("quality") or {})
            if recognition.get("title_hint_fallback"):
                flags = list(quality.get("flags") or [])
                if "title-hint-fallback" not in flags:
                    flags.append("title-hint-fallback")
                quality["flags"] = flags
            if gate.get("segment_failed"):
                flags = list(quality.get("flags") or [])
                if "segment-failed" not in flags:
                    flags.append("segment-failed")
                if gate.get("ocr_failed") and "ocr-failed" not in flags:
                    flags.append("ocr-failed")
                quality["flags"] = flags
                if gate.get("ocr_failed"):
                    quality["status"] = "needs_review"
            engines = list(
                recognition.get("engines")
                or (
                    ["qwen-vl-ocr"]
                    if used_qwen
                    else [getattr(self.ocr, "backend", None)]
                )
            )
            mapped.append(
                {
                    "region_id": region_id,
                    "order": int(region.get("order") or index),
                    "label": label,
                    "article_id": region.get("article_id") or f"article-{region_id}",
                    "direction": direction,
                    "bbox": bbox,
                    "pixel_bbox": pixel_box,
                    "raw_text": text,
                    "final_region_text": text,
                    "confidence": recognition.get("confidence") or 0.0,
                    "quality": quality,
                    "text_blocks": page_blocks,
                    "crop_url": f"/api/tasks/{task_id}/crops/{crop_path.name}",
                    "engines": engines,
                    "ocr_engine": "qwen-vl-ocr" if used_qwen else (
                        getattr(self.ocr, "backend", None)
                    ),
                    "qwen_orientation": (
                        recognition.get("orientation") if used_qwen else None
                    ),
                    "qwen_fallback_reason": recognition.get("qwen_fallback_reason"),
                    "ocr_conflicts": conflicts,
                    "glyph_arbitrations": arbitrations,
                    "secondary_text": recognition.get("secondary_text") or "",
                    "has_ink": has_ink,
                    "ink_ratio": round(ink_ratio, 5),
                    "empty_reason": empty_reason,
                    "notes": notes,
                    "title_hint": title_hint,
                    "title_bbox_rescued": bool(
                        recognition.get("title_bbox_rescued")
                        or recognition.get("title_hint_fallback")
                    ),
                    "failure_gate": {
                        "segment_failed": gate.get("segment_failed"),
                        "ocr_failed": gate.get("ocr_failed"),
                        "triggers": gate.get("triggers") or [],
                        "check_flags": gate.get("check_flags") or [],
                        "suspect_count": gate.get("suspect_count") or 0,
                        "metrics": gate.get("metrics") or {},
                    },
                    "ocr_failed": bool(gate.get("ocr_failed")),
                }
            )
        return mapped

    @staticmethod
    def _estimate_column_pitch(layout_regions: List[Dict]) -> float:
        widths = [
            float((r.get("bbox") or {}).get("width") or 0)
            for r in layout_regions
            if (r.get("label") or "body") == "body"
            and float((r.get("bbox") or {}).get("width") or 0) > 0
        ]
        if not widths:
            return 0.044
        widths.sort()
        return max(0.02, min(0.08, widths[len(widths) // 2]))

    @staticmethod
    def _compact_han(text: str) -> str:
        return "".join(ch for ch in str(text or "") if "\u4e00" <= ch <= "\u9fff")

    def _title_ocr_looks_wrong(self, text: str, title_hint: str = "") -> bool:
        compact = self._compact_han(text)
        if not compact:
            return True
        hint = self._compact_han(title_hint)
        if hint:
            # Exact / near-exact headline match.
            if hint in compact or compact in hint:
                return len(compact) > len(hint) + 8
            # Long OCR on a title crop is almost always neighboring body bleed.
            if len(compact) > max(14, len(hint) + 6):
                return True
            overlap = sum(1 for ch in hint if ch in compact)
            if overlap >= max(2, (len(hint) + 1) // 2):
                return False
            return True
        # No hint: titles are usually short phrases.
        return len(compact) > 22

    def _score_title_ocr(self, text: str, title_hint: str = "") -> float:
        compact = self._compact_han(text)
        if not compact:
            return -2.0
        score = 0.0
        length = len(compact)
        if 2 <= length <= 18:
            score += 1.5
        elif length <= 25:
            score += 0.4
        else:
            score -= min(2.0, (length - 25) * 0.08)
        hint = self._compact_han(title_hint)
        if hint:
            overlap = sum(1 for ch in hint if ch in compact)
            score += overlap * 0.55
            if compact == hint or hint in compact or compact in hint:
                score += 1.5
        return score

    def _recognize_region_crop(
        self,
        *,
        image,
        crop,
        pixel_box: Dict,
        bbox: Dict,
        direction: str,
        label: str,
        title_hint: str,
        column_pitch: float,
        pad_ratio: float,
        qwen,
        prefer_qwen: bool,
    ):
        """OCR one crop; for titles, search nearby bboxes if result looks like body."""
        recognition, used_qwen, prepared, qwen_error = self._ocr_single_crop(
            crop, direction, qwen, prefer_qwen
        )
        text = recognition.get("full_text") or ""
        best = (
            crop,
            pixel_box,
            bbox,
            recognition,
            used_qwen,
            prepared,
            qwen_error,
            self._score_title_ocr(text, title_hint),
        )
        if label not in {"title", "subtitle"}:
            return best[:7]
        if not self._title_ocr_looks_wrong(text, title_hint) and best[7] >= 1.0:
            return best[:7]

        # Limited horizontal re-crop search (prefer rightward — common offset).
        deltas = (
            column_pitch,
            0.5 * column_pitch,
            1.5 * column_pitch,
            -0.5 * column_pitch,
            2.0 * column_pitch,
        )
        for delta in deltas:
            candidate_bbox = LayoutEngine._clamp_bbox(
                {
                    "x": float(bbox["x"]) + delta,
                    "y": float(bbox["y"]),
                    "width": min(float(bbox["width"]), column_pitch * 1.2),
                    "height": float(bbox["height"]),
                }
            )
            try:
                cand_crop, cand_box = self._crop(
                    image, candidate_bbox, pad_ratio=pad_ratio
                )
            except ValueError:
                continue
            cand_rec, cand_qwen, cand_prep, cand_err = self._ocr_single_crop(
                cand_crop, direction, qwen, prefer_qwen
            )
            cand_text = cand_rec.get("full_text") or ""
            cand_score = self._score_title_ocr(cand_text, title_hint)
            # Prefer rightward when close.
            if cand_score > best[7] + (0.15 if delta > 0 else 0.35):
                cand_rec = dict(cand_rec)
                cand_rec["title_bbox_rescued"] = True
                best = (
                    cand_crop,
                    cand_box,
                    candidate_bbox,
                    cand_rec,
                    cand_qwen,
                    cand_prep,
                    cand_err,
                    cand_score,
                )
                if cand_score >= 2.5 or (
                    title_hint
                    and not self._title_ocr_looks_wrong(cand_text, title_hint)
                ):
                    break
        return best[:7]

    def _ocr_single_crop(self, crop, direction: str, qwen, prefer_qwen: bool):
        recognition: Dict = {}
        prepared = None
        used_qwen = False
        qwen_error: str | None = None
        region_prefer_qwen = prefer_qwen and columnwise_qwen_enabled(direction)
        if qwen is not None and region_prefer_qwen:
            try:
                recognition = qwen.recognize_crop(crop, direction=direction)
                used_qwen = bool(str(recognition.get("full_text") or "").strip())
                if not used_qwen and self._ink_ratio(crop) >= 0.004:
                    qwen_error = "qwen returned empty on inky crop"
                    used_qwen = False
            except Exception as error:
                qwen_error = str(error)
                used_qwen = False
                recognition = {}
        if not used_qwen:
            prepared = prepare_crop_for_ocr(crop, direction)
            if hasattr(self.ocr, "recognize_consensus"):
                recognition = self.ocr.recognize_consensus(prepared, direction)
            else:
                recognition = self.ocr.recognize(prepared, direction)
            if qwen_error:
                recognition = dict(recognition)
                recognition["qwen_fallback_reason"] = qwen_error
        return recognition, used_qwen, prepared, qwen_error

    @staticmethod
    def _ink_ratio(image) -> float:
        """裁切图墨迹占比，用于区分「真空白」与「有字 OCR 失败」。"""
        if image is None:
            return 0.0
        try:
            import numpy as np

            gray = (
                cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                if getattr(image, "ndim", 0) == 3
                else image
            )
            if gray is None or gray.size == 0:
                return 0.0
            blurred = cv2.GaussianBlur(gray, (3, 3), 0)
            _, ink = cv2.threshold(
                blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
            )
            return float(np.count_nonzero(ink)) / float(ink.size)
        except Exception:
            return 0.0

    def _apply_glyph_arbitration(
        self,
        crop_image,
        text: str,
        conflicts: List[Dict],
        arbiter: GlyphArbiter,
        *,
        primary_confidence: float | None = None,
        secondary_confidence: float | None = None,
    ) -> tuple[str, List[Dict]]:
        """对多引擎冲突字做候选约束仲裁；失败则多数投票或〔待辨〕。

        单字供数：按紧凑串均分近似框 → ``prepare_glyph_crop``（摆正/224px/动态 pad）。
        双引擎整段置信均低时跳过 VLM，直接〔待辨〕（防假冲突风暴）。
        """
        from glyph_arbiter import (
            DEFAULT_DUAL_ENGINE_LOW_CONF,
            approximate_char_boxes,
            both_engines_low_confidence,
            prepare_glyph_crop,
        )

        if not conflicts:
            return text, []
        compact = "".join(ch for ch in text if not ch.isspace())
        # 仲裁针对紧凑串；再映射回原文过复杂，这里用 consensus 紧凑串重建
        chars = list(compact)
        decisions: List[Dict] = []
        skip_vlm = both_engines_low_confidence(
            primary_confidence, secondary_confidence
        )

        # prepared 图已是 OCR 朝向（竖排已旋转），按横排均分近似单字框
        char_boxes: List[Dict] = []
        if (
            crop_image is not None
            and getattr(crop_image, "size", 0)
            and compact
        ):
            h, w = crop_image.shape[:2]
            char_boxes = approximate_char_boxes(
                [[0, 0], [w, 0], [w, h], [0, h]],
                compact,
                direction="horizontal-ltr",
            )

        for conflict in conflicts:
            idx = int(conflict.get("index") or 0)
            candidates = list(conflict.get("candidates") or [])
            engines = conflict.get("engines")
            engines_dict = engines if isinstance(engines, dict) else None

            if skip_vlm:
                decision = {
                    "glyph": UNCERTAIN_MARK,
                    "confidence": 0.0,
                    "source": "dual-engine-low-confidence",
                    "candidates": candidates,
                    "reason": (
                        f"双引擎置信均<{DEFAULT_DUAL_ENGINE_LOW_CONF}，"
                        "跳过冲突 VLM，标待辨"
                    ),
                    "engines": engines_dict,
                }
            elif arbiter.available:
                vision_input = crop_image
                if char_boxes and 0 <= idx < len(char_boxes):
                    glyph_crop = prepare_glyph_crop(
                        crop_image,
                        char_boxes[idx].get("bbox"),
                        direction="horizontal-ltr",
                    )
                    if glyph_crop is not None and getattr(glyph_crop, "size", 0):
                        vision_input = glyph_crop
                decision = arbiter.arbitrate(
                    vision_input, candidates, engines=engines_dict
                )
            else:
                # 无视觉：空引擎单候选不得多数投票盲过
                if engines_dict is not None and any(
                    str(v or "") == "" for v in engines_dict.values()
                ):
                    decision = {
                        "glyph": UNCERTAIN_MARK,
                        "confidence": 0.0,
                        "source": "single-candidate-empty-engine",
                        "candidates": candidates,
                        "reason": "单候选来自引擎空输出，拒绝盲过",
                        "engines": engines_dict,
                    }
                else:
                    decision = majority_vote(candidates)
                    if decision.get("glyph") == UNCERTAIN_MARK and candidates:
                        # 最终兜底：保守纠错表对双字词的命中由 correction 层处理；
                        # 单字冲突无依据时标待辨。
                        decision = {
                            **decision,
                            "glyph": UNCERTAIN_MARK,
                            "source": "conflict-uncertain",
                        }
            decisions.append({**conflict, "arbitration": decision})
            glyph = str(decision.get("glyph") or UNCERTAIN_MARK)
            if 0 <= idx < len(chars):
                chars[idx] = glyph
            elif glyph and glyph != UNCERTAIN_MARK:
                chars.append(glyph)
        # 冲突后以紧凑串为 raw_text（原空白已在 OCR 拼接中不稳定）
        return "".join(chars), decisions

    def _apply_char_glyph_arbitration(
        self,
        crop_image,
        text: str,
        text_blocks: List[Dict],
        arbiter: GlyphArbiter,
        *,
        direction: str = "horizontal-ltr",
    ) -> tuple[str, List[Dict]]:
        """形近强制 + 真字框优先的单字/digram 仲裁（今本/今天 等）。"""
        if not text_blocks:
            # 无块信息时把整段当一块
            text_blocks = [
                {
                    "text": text,
                    "confidence": 0.5,
                    "bbox": [
                        [0, 0],
                        [max(1, crop_image.shape[1] - 1), 0],
                        [
                            max(1, crop_image.shape[1] - 1),
                            max(1, crop_image.shape[0] - 1),
                        ],
                        [0, max(1, crop_image.shape[0] - 1)],
                    ],
                }
            ]
        all_decisions: List[Dict] = []
        rebuilt_parts: List[str] = []
        for block in text_blocks:
            block_text = str(block.get("text") or "")
            if not block_text.strip():
                rebuilt_parts.append(block_text)
                continue
            # force_confusable=True：形近命中无视行分（「今天」0.937 必进）
            result = arbiter.arbitrate_low_confidence_chars(
                crop_image, block, direction=direction, force_confusable=True
            )
            decisions = result.get("decisions") or []
            if decisions:
                all_decisions.extend(decisions)
                compact_new = result.get("text") or ""
                rebuilt_parts.append(_rebuild_with_spaces(block_text, compact_new))
            else:
                rebuilt_parts.append(block_text)
        if not all_decisions:
            return text, []
        new_text = "\n".join(p for p in rebuilt_parts if p is not None)
        return new_text or text, all_decisions

    def _attach_coverage_index(
        self, page_number: int, mapped_regions: List[Dict]
    ) -> Dict:
        """生成 P01-B01-C01-L01 覆盖清单并核对，漏区写入 warnings。"""
        index = build_region_index(page_number, mapped_regions)
        transcribed = [
            region["region_id"]
            for region in mapped_regions
            if str(region.get("raw_text") or "").strip()
        ]
        mark_transcribed(index, transcribed)
        report = check_coverage(index)
        return {"regions": index, "check": report}

    @staticmethod
    def _map_crop_blocks_to_page(
        blocks: List[Dict], pixel_box: Dict, direction: str
    ) -> List[Dict]:
        """把裁剪（及竖排旋转）坐标系下的 bbox 映射回整页像素坐标。"""
        from ocr_engine import _map_char_entry_from_rotate_90_cw

        ox = int(pixel_box["x"])
        oy = int(pixel_box["y"])
        crop_h = int(pixel_box["height"])
        mapped: List[Dict] = []
        for block in blocks:
            bbox = block.get("bbox") or []
            chars = list(block.get("chars") or [])
            if direction == "vertical-rtl":
                if bbox:
                    bbox = OCREngine._map_bbox_from_rotate_90_cw(bbox, crop_h)
                if chars:
                    chars = [
                        _map_char_entry_from_rotate_90_cw(entry, crop_h)
                        for entry in chars
                    ]
            page_bbox = [[float(point[0]) + ox, float(point[1]) + oy] for point in bbox]
            page_chars = []
            for entry in chars:
                mapped_entry = dict(entry)
                entry_bbox = entry.get("bbox") or []
                if entry_bbox:
                    mapped_entry["bbox"] = [
                        [float(point[0]) + ox, float(point[1]) + oy]
                        for point in entry_bbox
                    ]
                    xs = [p[0] for p in mapped_entry["bbox"]]
                    ys = [p[1] for p in mapped_entry["bbox"]]
                    mapped_entry["bbox_xyxy"] = [min(xs), min(ys), max(xs), max(ys)]
                elif entry.get("bbox_xyxy"):
                    raw = [float(v) for v in entry["bbox_xyxy"][:4]]
                    mapped_entry["bbox_xyxy"] = [
                        raw[0] + ox,
                        raw[1] + oy,
                        raw[2] + ox,
                        raw[3] + oy,
                    ]
                page_chars.append(mapped_entry)
            out = {**block, "bbox": page_bbox}
            if page_chars:
                out["chars"] = page_chars
            mapped.append(out)
        return mapped

    @staticmethod
    def _block_center_xy(bbox) -> tuple[float, float]:
        if isinstance(bbox, dict):
            return (
                float(bbox["x"]) + float(bbox["width"]) / 2.0,
                float(bbox["y"]) + float(bbox["height"]) / 2.0,
            )
        xs = [float(point[0]) for point in bbox]
        ys = [float(point[1]) for point in bbox]
        return sum(xs) / len(xs), sum(ys) / len(ys)

    @staticmethod
    def _point_in_norm_bbox(nx: float, ny: float, bbox: Dict) -> bool:
        x0 = float(bbox["x"])
        y0 = float(bbox["y"])
        x1 = x0 + float(bbox["width"])
        y1 = y0 + float(bbox["height"])
        return x0 <= nx <= x1 and y0 <= ny <= y1

    @classmethod
    def _sort_blocks_by_direction(
        cls, blocks: List[Dict], direction: str
    ) -> List[Dict]:
        def sort_key(block: Dict):
            cx, cy = cls._block_center_xy(block.get("bbox") or [[0, 0]])
            if direction == "vertical-rtl":
                return (-cx, cy)
            return (cy, cx)

        return sorted(blocks, key=sort_key)

    @classmethod
    def _map_blocks_to_layout_regions(
        cls,
        blocks: List[Dict],
        layout_regions: List[Dict],
        page_width: int,
        page_height: int,
        page_direction: str,
    ) -> List[Dict]:
        """把整页 OCR blocks 映射到视觉版面 regions，并按阅读方向排序拼文本。"""
        width = max(float(page_width), 1.0)
        height = max(float(page_height), 1.0)
        buckets: Dict[str, List[Dict]] = {
            str(region.get("id") or f"r{index}"): []
            for index, region in enumerate(layout_regions, 1)
        }
        region_by_id = {
            str(region.get("id") or f"r{index}"): region
            for index, region in enumerate(layout_regions, 1)
        }
        loose_blocks: List[Dict] = []

        for block in blocks:
            cx, cy = cls._block_center_xy(block.get("bbox") or [[0, 0]])
            nx, ny = cx / width, cy / height
            hit_id = None
            for region_id, region in region_by_id.items():
                if cls._point_in_norm_bbox(nx, ny, region["bbox"]):
                    hit_id = region_id
                    break
            if hit_id is not None:
                buckets[hit_id].append(block)
                block["region_id"] = hit_id
                continue

            # 未命中：归到最近 region；若无可用 region 则进 loose
            best_id = None
            best_dist = float("inf")
            for region_id, region in region_by_id.items():
                rcx, rcy = cls._block_center_xy(region["bbox"])
                dist = (nx - rcx) ** 2 + (ny - rcy) ** 2
                if dist < best_dist:
                    best_dist = dist
                    best_id = region_id
            if best_id is not None:
                buckets[best_id].append(block)
                block["region_id"] = best_id
            else:
                loose_blocks.append(block)
                block["region_id"] = "loose"

        mapped: List[Dict] = []
        for index, region in enumerate(layout_regions, 1):
            region_id = str(region.get("id") or f"r{index}")
            direction = region.get("direction") or page_direction
            ordered = cls._sort_blocks_by_direction(
                buckets.get(region_id, []), direction
            )
            for reading_index, block in enumerate(ordered, 1):
                block["region_reading_order"] = reading_index
            text = "\n".join(
                str(block.get("text") or "") for block in ordered if block.get("text")
            )
            confidence = (
                sum(float(block.get("confidence") or 0) for block in ordered)
                / len(ordered)
                if ordered
                else 0.0
            )
            mapped.append(
                {
                    "region_id": region_id,
                    "order": int(region.get("order") or index),
                    "label": region.get("label") or "body",
                    "article_id": region.get("article_id") or f"article-{region_id}",
                    "direction": direction,
                    "bbox": region.get("bbox"),
                    "raw_text": text,
                    "final_region_text": text,
                    "confidence": confidence,
                    "text_blocks": ordered,
                }
            )

        if loose_blocks:
            ordered_loose = cls._sort_blocks_by_direction(loose_blocks, page_direction)
            text = "\n".join(
                str(block.get("text") or "")
                for block in ordered_loose
                if block.get("text")
            )
            mapped.append(
                {
                    "region_id": "loose",
                    "order": max((r["order"] for r in mapped), default=0) + 1,
                    "label": "body",
                    "article_id": "loose",
                    "direction": page_direction,
                    "bbox": {"x": 0, "y": 0, "width": 1, "height": 1},
                    "raw_text": text,
                    "final_region_text": text,
                    "confidence": (
                        sum(
                            float(block.get("confidence") or 0)
                            for block in ordered_loose
                        )
                        / len(ordered_loose)
                        if ordered_loose
                        else 0.0
                    ),
                    "text_blocks": ordered_loose,
                }
            )

        mapped.sort(key=lambda item: int(item.get("order") or 0))
        return mapped

    @classmethod
    def _regions_from_columns(
        cls,
        blocks: List[Dict],
        columns: List[Dict],
        page_direction: str,
        page_number: int,
    ) -> List[Dict]:
        """投影分栏回退：把带 column_index 的 blocks 收成伪 region 列表。"""
        if not columns:
            text = "\n".join(
                str(block.get("text") or "") for block in blocks if block.get("text")
            )
            return [
                {
                    "region_id": "wholepage",
                    "order": 1,
                    "label": "body",
                    "article_id": f"page-{page_number}",
                    "direction": page_direction,
                    "bbox": {"x": 0, "y": 0, "width": 1, "height": 1},
                    "raw_text": text,
                    "final_region_text": text,
                    "confidence": (
                        sum(float(b.get("confidence") or 0) for b in blocks)
                        / len(blocks)
                        if blocks
                        else 0.0
                    ),
                    "text_blocks": blocks,
                }
            ]

        by_column: Dict[int, List[Dict]] = {}
        for block in blocks:
            by_column.setdefault(int(block.get("column_index", 0)), []).append(block)

        regions: List[Dict] = []
        for column in columns:
            column_index = int(column.get("column_index", 0))
            col_blocks = cls._sort_blocks_by_direction(
                by_column.get(column_index, []), page_direction
            )
            text = "\n".join(
                str(block.get("text") or "")
                for block in col_blocks
                if block.get("text")
            )
            regions.append(
                {
                    "region_id": f"col-{column_index}",
                    "order": column_index + 1,
                    "label": "body",
                    "article_id": f"page-{page_number}",
                    "direction": page_direction,
                    "bbox": None,
                    "column_index": column_index,
                    "raw_text": text,
                    "final_region_text": text,
                    "confidence": (
                        sum(float(b.get("confidence") or 0) for b in col_blocks)
                        / len(col_blocks)
                        if col_blocks
                        else 0.0
                    ),
                    "text_blocks": col_blocks,
                }
            )
        return regions

    def queue_correction(
        self, task_id: str, page_numbers: List[int] | None = None
    ) -> Dict:
        if not self.ai.available:
            raise WorkflowStateError(
                "AI is not configured. Add an API key before semantic correction"
            )
        task = self.store.load(task_id)
        if task["status"] not in {"ocr_ready", "correction_ready"}:
            raise WorkflowStateError("OCR must finish before AI correction")
        raw = self._read_json(task_id, "ocr.json")
        available = {page["page_number"] for page in raw["pages"]}
        requested = sorted(set(page_numbers or available))
        if not requested or not set(requested).issubset(available):
            raise WorkflowStateError("Only pages with completed OCR can be corrected")
        task.update(
            status="correction_queued",
            stage="correction",
            error=None,
            correction_request={"page_numbers": requested},
        )
        return self.store.save(task)

    def run_correction(
        self, task_id: str, page_numbers: List[int] | None = None
    ) -> None:
        try:
            task = self.store.load(task_id)
            raw = self._read_json(task_id, "ocr.json")
            requested = sorted(
                set(
                    page_numbers
                    or task.get("correction_request", {}).get("page_numbers")
                    or [page["page_number"] for page in raw["pages"]]
                )
            )
            raw_pages = [
                page for page in raw["pages"] if page["page_number"] in requested
            ]
            corrected_path = self.store.task_dir(task_id) / "corrected.json"
            previous = (
                self._read_json(task_id, "corrected.json")
                if corrected_path.exists()
                else {"pages": []}
            )
            corrected_by_page = {
                page["page_number"]: page for page in previous.get("pages", [])
            }
            task.update(status="correction_running", stage="correction")
            task["progress"] = {
                "current": 0,
                "total": len(raw_pages),
                "message": "正在进行 AI 语义校正",
            }
            self.store.save(task)
            for index, page in enumerate(raw_pages, 1):
                page_image = (
                    self.store.task_dir(task_id)
                    / "pages"
                    / f"page_{page['page_number']:03d}.png"
                )
                if hasattr(self.ai, "compose_page") and any(
                    region.get("visual_text") for region in page["regions"]
                ):
                    corrected = self.ai.compose_page(
                        page["page_number"], page["regions"], page.get("raw_text", "")
                    )
                    corrected["transcription_mode"] = "vision-regions+text-compose"
                else:
                    try:
                        corrected = self.ai.correct_page(
                            page["page_number"],
                            page["regions"],
                            page.get("raw_text", ""),
                            page_image=page_image,
                        )
                    except TypeError:
                        corrected = self.ai.correct_page(
                            page["page_number"],
                            page["regions"],
                            page.get("raw_text", ""),
                        )
                corrected["page_number"] = page["page_number"]
                corrected_by_page[page["page_number"]] = (
                    self._apply_pluggable_correction(task, corrected)
                )
                result = self._save_corrected_result(
                    task_id, list(corrected_by_page.values()), raw
                )
                task["progress"] = {
                    "current": index,
                    "total": len(raw_pages),
                    "message": f"已校正第 {index}/{len(raw_pages)} 页",
                }
                self.store.save(task)
            result = self._save_corrected_result(
                task_id, list(corrected_by_page.values()), raw
            )
            task.update(
                status="correction_ready",
                stage="correction",
                correction={
                    "completed_pages": [
                        page["page_number"] for page in result["pages"]
                    ],
                    "result_url": f"/api/tasks/{task_id}/correction",
                },
                progress={
                    "current": len(raw_pages),
                    "total": len(raw_pages),
                    "message": "AI 语义校正完成",
                },
            )
            self.store.save(task)
        except Exception as error:
            self._fail(task_id, "correction", error)

    def result(self, task_id: str, kind: str) -> Dict:
        name = "corrected.json" if kind == "correction" else "ocr.json"
        return self._read_json(task_id, name)

    def update_ocr_text(self, task_id: str, page_updates: List[Dict]) -> Dict:
        result = self._read_json(task_id, "ocr.json")
        updates = {
            int(item["page_number"]): str(item.get("raw_text", ""))
            for item in page_updates
        }
        available = {page["page_number"] for page in result["pages"]}
        if not updates or not set(updates).issubset(available):
            raise WorkflowStateError("Only pages with completed OCR can be edited")
        for page in result["pages"]:
            if page["page_number"] in updates:
                page["raw_text"] = updates[page["page_number"]]
                page["manually_edited"] = True
        saved = self._save_ocr_result(task_id, result["pages"])
        corrected_path = self.store.task_dir(task_id) / "corrected.json"
        if corrected_path.exists():
            corrected = self._read_json(task_id, "corrected.json")
            remaining = [
                page
                for page in corrected.get("pages", [])
                if page["page_number"] not in updates
            ]
            self._save_corrected_result(task_id, remaining, saved)
            task = self.store.load(task_id)
            task.update(
                status="ocr_ready",
                stage="ocr",
                correction={
                    "completed_pages": [page["page_number"] for page in remaining],
                    "result_url": f"/api/tasks/{task_id}/correction",
                    "stale_pages": sorted(updates),
                },
            )
            self.store.save(task)
        return saved

    def update_corrected_text(self, task_id: str, page_updates: List[Dict]) -> Dict:
        raw = self._read_json(task_id, "ocr.json")
        result = self._read_json(task_id, "corrected.json")
        updates = {
            int(item["page_number"]): str(item.get("corrected_text", ""))
            for item in page_updates
        }
        available = {page["page_number"] for page in result.get("pages", [])}
        if not updates or not set(updates).issubset(available):
            raise WorkflowStateError(
                "Only pages with an AI correction draft can be edited"
            )
        for page in result["pages"]:
            if page["page_number"] in updates:
                page["corrected_text"] = updates[page["page_number"]]
                page["manually_edited"] = True
        saved = self._save_corrected_result(task_id, result["pages"], raw)
        task = self.store.load(task_id)
        task.update(
            status="correction_ready",
            stage="correction",
            correction={
                "completed_pages": [page["page_number"] for page in saved["pages"]],
                "result_url": f"/api/tasks/{task_id}/correction",
            },
        )
        self.store.save(task)
        return saved

    def document_text(self, task_id: str) -> str:
        task_dir = self.store.task_dir(task_id)
        corrected = task_dir / "corrected.txt"
        raw = task_dir / "raw.txt"
        path = corrected if corrected.exists() else raw
        if not path.exists():
            raise WorkflowStateError("No OCR text is available")
        return path.read_text(encoding="utf-8")

    def summarize(self, task_id: str, instruction: str) -> Dict:
        return self.ai.summarize_document(self.document_text(task_id), instruction)

    def answer(self, task_id: str, question: str) -> Dict:
        return self.ai.answer(self.document_text(task_id), question)

    def _crop(self, image, bbox: Dict, pad_ratio: float = 0.003):
        height, width = image.shape[:2]
        x1, y1 = int(bbox["x"] * width), int(bbox["y"] * height)
        x2, y2 = int((bbox["x"] + bbox["width"]) * width), int(
            (bbox["y"] + bbox["height"]) * height
        )
        pad = max(2, int(min(width, height) * max(0.0, float(pad_ratio))))
        x1, y1, x2, y2 = (
            max(0, x1 - pad),
            max(0, y1 - pad),
            min(width, x2 + pad),
            min(height, y2 + pad),
        )
        if x2 <= x1 or y2 <= y1:
            raise ValueError("OCR region has an empty bounding box")
        return image[y1:y2, x1:x2], {
            "x": x1,
            "y": y1,
            "width": x2 - x1,
            "height": y2 - y1,
        }

    @staticmethod
    def _texts_disagree(left: str, right: str) -> bool:
        left_chars = "".join((left or "").split())
        right_chars = "".join((right or "").split())
        if not left_chars or not right_chars:
            return bool(left_chars or right_chars)
        if left_chars == right_chars:
            return False
        matcher = SequenceMatcher(None, left_chars, right_chars)
        return 1.0 - matcher.ratio() > 0.18

    def _write_json(self, task_id: str, name: str, value: Dict):
        path = self.store.task_dir(task_id) / name
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(
            json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temp.replace(path)

    def _save_ocr_result(self, task_id: str, pages: List[Dict]) -> Dict:
        ordered = sorted(pages, key=lambda page: page["page_number"])
        lines = []
        for page in ordered:
            lines.extend(
                [
                    f"========== Page {page['page_number']} ==========",
                    page.get("raw_text", ""),
                    "",
                ]
            )
        result = {
            "task_id": task_id,
            "engine": self.ocr.backend,
            "pages": ordered,
            "full_text": "\n".join(lines),
            "updated_at": utc_now(),
        }
        self._write_json(task_id, "ocr.json", result)
        (self.store.task_dir(task_id) / "raw.txt").write_text(
            result["full_text"], encoding="utf-8"
        )
        return result

    def _run_transcription_agent(
        self,
        *,
        task: Dict,
        task_id: str,
        page_number: int,
        mapped_regions: List[Dict],
        coverage: Dict | None,
        page_image: Path,
        direction: str,
    ) -> Dict:
        """忠实誊录 Agent：质量校验聚合 + 最多 3 轮自检回炉 + 写校勘报告。"""
        agent = TranscriptionAgent(self.ai, max_rounds=AGGREGATE_MAX_ATTEMPTS)

        def aggregate_once(
            regions: List[Dict], aggregate_hint: str = ""
        ) -> Dict:
            return self._aggregate_with_retry(
                self.ai.aggregate_by_regions,
                page_number,
                regions,
                page_image=page_image,
                direction=direction,
                base_hint=aggregate_hint,
            )

        # 不做失败区 / 待辨区视觉补录：誊录稿以 OCR 原文完整输出 + 低置信标注
        result = agent.run(
            page_number=page_number,
            regions=mapped_regions,
            aggregate_once=aggregate_once,
            coverage=coverage,
            task=task,
            reocr_region=None,
        )
        result = self._enrich_articles_with_title_hints(result, mapped_regions)
        report = result.get("collation_report")
        if report:
            paths = write_collation_report(
                self.store.task_dir(task_id), report, also_markdown=True
            )
            result["collation_report_files"] = paths
            task.setdefault("collation", {})
            if isinstance(task["collation"], dict):
                task["collation"].update(
                    {
                        "result_url": f"/api/tasks/{task_id}/export/collation",
                        "markdown_url": f"/api/tasks/{task_id}/export/collation-md",
                        "pages": list(
                            {
                                *(task["collation"].get("pages") or []),
                                page_number,
                            }
                        ),
                    }
                )
        return result

    @staticmethod
    def _enrich_articles_with_title_hints(
        aggregated: Dict, regions: List[Dict]
    ) -> Dict:
        """用 layout notes / title_hint 补空标题，并把未入篇的标题提示挂成独立短篇。"""
        result = dict(aggregated or {})
        articles = [dict(a) for a in (result.get("articles") or []) if isinstance(a, dict)]
        hints: List[str] = []
        for region in regions or []:
            if (region.get("label") or "") not in {"title", "subtitle"}:
                continue
            hint = str(
                region.get("title_hint")
                or title_hint_from_notes(region.get("notes") or "")
            ).strip()
            text = str(
                region.get("raw_text") or region.get("final_region_text") or ""
            ).strip()
            # Prefer OCR title when it looks like a short headline.
            candidate = text if 1 < len(DocumentWorkflow._compact_han(text)) <= 18 else ""
            title = candidate or hint
            if title:
                hints.append(title)

        used = set()
        skip_kinds = {
            "masthead",
            "metadata",
            "advertisement",
            "caption",
            "notice",
            "announcement",
        }
        for article in articles:
            title = str(article.get("title") or "").strip()
            if title:
                used.add(title)
                continue
            kind = str(article.get("kind") or "").strip().lower()
            if kind in skip_kinds:
                continue
            body = str(article.get("body") or "")
            if not body.strip():
                continue
            body_han = DocumentWorkflow._compact_han(body)
            for hint in hints:
                if hint in used:
                    continue
                hint_han = DocumentWorkflow._compact_han(hint)
                # Prefer hints whose characters already appear in the body.
                overlap = sum(1 for ch in hint_han if ch in body_han) if hint_han else 0
                if overlap >= max(1, min(2, len(hint_han))):
                    article["title"] = hint
                    used.add(hint)
                    warnings = list(result.get("warnings") or [])
                    warnings.append(f"空标题已由 layout notes 补为「{hint}」（低置信）")
                    result["warnings"] = warnings
                    break

        orphan_hints: List[str] = []
        for hint in hints:
            if hint in used:
                continue
            # Skip fragments that are already covered by a longer/ shorter kept title.
            if any(
                hint in other or other in hint
                for other in used
                if other and hint != other
            ):
                continue
            orphan_hints.append(hint)
            used.add(hint)

        # 禁止再挂「有标题无正文」空壳短篇；未入篇标题并入 metadata
        if orphan_hints:
            meta = next(
                (
                    a
                    for a in articles
                    if str(a.get("kind") or "").lower() == "metadata"
                ),
                None,
            )
            blob = "\n".join(orphan_hints)
            if meta is None:
                articles.append(
                    {
                        "id": f"metadata-orphan-titles",
                        "title": "",
                        "subtitle": "",
                        "body": blob,
                        "direction": "vertical-rtl",
                        "kind": "metadata",
                    }
                )
            else:
                body = str(meta.get("body") or "").strip()
                meta["body"] = f"{body}\n{blob}".strip() if body else blob
            warnings = list(result.get("warnings") or [])
            warnings.append(
                "未绑定标题已并入 metadata（避免空正文标题篇）："
                + "、".join(orphan_hints)
            )
            result["warnings"] = warnings

        result["articles"] = articles
        # 标题补全/降级后重建全文，保持「标题紧跟正文」
        try:
            from proofread_guard import _rebuild_corrected_text

            result["corrected_text"] = _rebuild_corrected_text(articles)
        except Exception:
            pass
        return result

    def _vision_reocr_region(
        self,
        *,
        task_id: str,
        page_number: int,
        page_image: Path,
        region: Dict,
    ) -> Dict:
        """裁切区域视觉转写（保留工具方法；誊录 Agent 路径已停用，不再自动补录）。

        只做字形转写，不编造；看不清则保持原状。
        """
        updated = dict(region)
        if not getattr(self.ai, "supports_vision", False):
            return updated
        if not hasattr(self.ai, "transcribe_region"):
            return updated

        crop_path = self._resolve_region_crop_path(
            task_id=task_id,
            page_number=page_number,
            page_image=page_image,
            region=region,
        )
        if crop_path is None or not crop_path.exists():
            return updated

        try:
            visual = self.ai.transcribe_region(crop_path, region, page_number)
        except Exception:
            return updated

        text = str((visual or {}).get("text") or "").strip()
        if not text:
            # 整块不可辨：不编造，保留原空/原文
            uncertain = str((visual or {}).get("uncertain") or "").strip()
            if uncertain:
                updated["visual_uncertain"] = uncertain
            updated["vision_reocr_empty"] = True
            return updated

        updated["raw_text"] = text
        updated["final_region_text"] = text
        updated["visual_text"] = text
        try:
            conf = float((visual or {}).get("confidence") or 0.0)
        except (TypeError, ValueError):
            conf = 0.0
        updated["confidence"] = max(float(region.get("confidence") or 0.0), conf)
        updated["visual_confidence"] = conf
        updated["ocr_failed"] = False
        updated["_vision_reocr"] = True
        if (visual or {}).get("uncertain"):
            updated["visual_uncertain"] = str(visual.get("uncertain") or "")
        return updated

    def _resolve_region_crop_path(
        self,
        *,
        task_id: str,
        page_number: int,
        page_image: Path,
        region: Dict,
    ) -> Path | None:
        """解析区域裁切图：优先已有 crops，否则按 bbox 从整页重裁。"""
        crops_dir = self.store.task_dir(task_id) / "crops"
        region_id = str(region.get("region_id") or region.get("id") or "")
        crop_url = str(region.get("crop_url") or "")
        candidates = []
        if crop_url:
            candidates.append(crops_dir / Path(crop_url).name)
        if region.get("crop_path"):
            candidates.append(Path(region["crop_path"]))
        if region_id:
            candidates.append(crops_dir / f"p{page_number:03d}_{region_id}.png")
        for path in candidates:
            if path and Path(path).exists():
                return Path(path)

        bbox = region.get("bbox")
        if not bbox or not page_image or not Path(page_image).exists():
            return None
        image = read_image(page_image)
        if image is None:
            return None
        try:
            crop, _pixel = self._crop(image, bbox)
        except Exception:
            return None
        crops_dir.mkdir(parents=True, exist_ok=True)
        out = crops_dir / f"p{page_number:03d}_{region_id or 'reocr'}.png"
        if write_image(out, crop):
            return out
        return None

    def _aggregate_with_retry(
        self,
        aggregate_fn: Callable[..., Dict],
        *args,
        max_attempts: int = AGGREGATE_MAX_ATTEMPTS,
        **kwargs,
    ) -> Dict:
        """对一次 LLM 聚合调用做质量校验 + 重试兜底。

        最多尝试 ``max_attempts`` 次；每次打分后保留最高分结果。
        全部不达标时不硬失败，返回得分最高的那次，并在 warnings 中说明。
        ``base_hint``（如虚增回炉提示）始终注入；第 2 次起再追加排序/标题质量提示。
        """
        base_hint = str(kwargs.pop("base_hint", "") or "").strip()
        best_result: Dict | None = None
        best_quality: Dict | None = None
        attempts_used = 0

        for attempt in range(1, max_attempts + 1):
            attempts_used = attempt
            call_kwargs = dict(kwargs)
            hints: List[str] = []
            if base_hint:
                hints.append(base_hint)
            if attempt > 1:
                hints.append(AGGREGATE_RETRY_HINT)
            if hints and self._aggregate_fn_accepts_hint(aggregate_fn):
                call_kwargs["hint"] = "\n".join(hints)
            result = aggregate_fn(*args, **call_kwargs)
            if not isinstance(result, dict):
                result = {
                    "articles": [],
                    "warnings": [f"聚合返回非 dict: {type(result)}"],
                }
            quality = score_aggregation(result)
            if best_result is None or quality["score"] > best_quality["score"]:
                best_result = result
                best_quality = quality
            if quality["ok"]:
                break

        assert best_result is not None and best_quality is not None
        warnings = list(best_result.get("warnings") or [])
        issues_preview = "; ".join(best_quality["issues"][:5]) or "无"
        if best_quality["ok"]:
            warnings.append(
                f"聚合质量校验: score={best_quality['score']:.2f} "
                f"ok=True threshold={OK_THRESHOLD} "
                f"attempts={attempts_used}/{max_attempts} "
                f"issues=[{issues_preview}]"
            )
        else:
            warnings.append(
                f"聚合质量未达标（已降级采用最高分结果）: "
                f"score={best_quality['score']:.2f} ok=False "
                f"threshold={OK_THRESHOLD} "
                f"attempts={attempts_used}/{max_attempts} "
                f"issues=[{issues_preview}]"
            )
        best_result["warnings"] = warnings
        return best_result

    @staticmethod
    def _aggregate_fn_accepts_hint(aggregate_fn: Callable[..., Dict]) -> bool:
        try:
            signature = inspect.signature(aggregate_fn)
        except (TypeError, ValueError):
            return True
        if any(
            param.kind == inspect.Parameter.VAR_KEYWORD
            for param in signature.parameters.values()
        ):
            return True
        return "hint" in signature.parameters

    def _apply_pluggable_correction(self, task: Dict, page_result: Dict) -> Dict:
        """文字级软后处理：AI 聚合/校正产出后、写 corrected.json 前。

        不改版面/阅读顺序/文章聚合等结构层语义，只替换文本字段。

        ``task["options"]["correction_mode"]`` 默认 ``"none"``（最小改动：
        保持既有流水线输出不变）。设为已注册策略名（如 ``"conservative"``）
        时启用；``"none"`` / 空 / off 跳过。
        """
        mode = (
            str((task.get("options") or {}).get("correction_mode") or "none")
            .strip()
            .lower()
        )
        if mode in {"", "none", "off", "false", "0"}:
            return page_result
        return apply_page_correction(page_result, get_corrector(mode))

    def _save_corrected_result(
        self, task_id: str, pages: List[Dict], raw: Dict
    ) -> Dict:
        ordered = sorted(pages, key=lambda page: page["page_number"])
        corrected_by_page = {page["page_number"]: page for page in ordered}
        lines = []
        for raw_page in sorted(raw["pages"], key=lambda page: page["page_number"]):
            corrected_page = corrected_by_page.get(raw_page["page_number"])
            # 以 OCR 原文为准完整输出，低置信区域加标注；不因待辨/低置信丢正文
            text = choose_transcript_text(
                corrected_page, ocr_page=raw_page
            ) or raw_page.get("raw_text", "")
            lines.extend(
                [f"========== Page {raw_page['page_number']} ==========", text, ""]
            )
        result = {
            "task_id": task_id,
            "pages": ordered,
            "full_text": "\n".join(lines),
            "generated_at": utc_now(),
        }
        self._write_json(task_id, "corrected.json", result)
        (self.store.task_dir(task_id) / "corrected.txt").write_text(
            result["full_text"], encoding="utf-8"
        )
        return result

    def _read_json(self, task_id: str, name: str) -> Dict:
        path = self.store.task_dir(task_id) / name
        if not path.exists():
            raise WorkflowStateError(f"Result is not available: {name}")
        return json.loads(path.read_text(encoding="utf-8"))

    def _fail(self, task_id: str, stage: str, error: Exception):
        try:
            task = self.store.load(task_id)
            task.update(
                status="failed",
                stage=stage,
                error={
                    "message": str(error),
                    "type": type(error).__name__,
                    "trace": traceback.format_exc(),
                },
            )
            self.store.save(task)
        except Exception:
            pass

    def generate_final_document(self, task_id: str, format: str = "markdown") -> str:
        """Generate a structured final document from OCR results.

        Args:
            task_id: Task identifier
            format: Output format ('markdown' or 'html')

        Returns:
            Path to generated document
        """
        from document_composer import DocumentComposer

        task = self.store.load(task_id)

        # Get OCR or corrected results
        corrected_path = self.store.task_dir(task_id) / "corrected.json"
        try:
            result = (
                self._read_json(task_id, "corrected.json")
                if corrected_path.exists()
                else self._read_json(task_id, "ocr.json")
            )
        except WorkflowStateError:
            result = self._read_json(task_id, "ocr.json")

        composer = DocumentComposer()
        ocr_mode = task.get("options", {}).get("ocr_mode", "regions")
        ai_articles = []
        for page in result.get("pages", []):
            ai_articles.extend(page.get("articles") or [])

        if ocr_mode in {"wholepage", "columnwise"} and ai_articles:
            content = composer.compose_from_ai_articles(ai_articles, task, fmt=format)
            extension = "html" if format == "html" else "md"
        elif format == "html":
            content = composer.compose_html(task, result["pages"])
            extension = "html"
        else:
            content = composer.compose_markdown(task, result["pages"])
            extension = "md"

        output_path = self.store.task_dir(task_id) / f"final_document.{extension}"
        output_path.write_text(content, encoding="utf-8")

        return str(output_path)

    def validate_quality(self, task_id: str) -> Dict:
        """Validate OCR quality and completeness.

        Args:
            task_id: Task identifier

        Returns:
            Validation report
        """
        from quality_validator import QualityValidator

        task = self.store.load(task_id)
        ocr_result_path = self.store.task_dir(task_id) / "ocr.json"
        task["ocr_result"] = (
            self._read_json(task_id, "ocr.json")
            if ocr_result_path.exists()
            else {"pages": []}
        )
        validator = QualityValidator(target_accuracy=0.95)

        return validator.validate_task(task)

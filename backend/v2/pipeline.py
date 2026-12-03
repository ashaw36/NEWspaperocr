"""v2 命令行：单页/多页 版面优先 OCR。

用法：
  python -m v2.pipeline page.jpg --out out_dir --engine qwen --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from . import assemble, layout as layout_mod
from .engines import make_engine


def imread_any(path: str) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"无法读取图像: {path}")
    return image


def run_page(
    image_path: str,
    out_dir: Path,
    *,
    engine_name: str = "qwen",
    workers: int = 8,
    page_label: str = "",
    gap_factor: float = 0.45,
    min_gap: int = 10,
    regroup: bool = True,
) -> dict:
    started = time.time()
    image = imread_any(image_path)
    t_layout = time.time()
    layout = layout_mod.build_layout_blocks(image)
    layout_seconds = time.time() - t_layout
    segments = layout["segments"]
    print(
        f"[layout] regions={len(layout['regions'])} segments={len(segments)} "
        f"char_size={layout['char_size']:.1f} ({layout_seconds:.1f}s)"
    )

    engine = make_engine(engine_name, max_workers=workers)
    cache_path = out_dir / ".cache" / "ocr_cache.json"
    if hasattr(engine, "load_cache"):
        engine.load_cache(cache_path)

    def progress(done: int, total: int) -> None:
        if done == total or done % 25 == 0:
            print(f"[ocr] {done}/{total}")

    t_ocr = time.time()
    engine.recognize_segments(image, segments, progress=progress)
    ocr_seconds = time.time() - t_ocr
    if hasattr(engine, "save_cache"):
        engine.save_cache()

    assemble.sync_segments(layout)
    assemble.rebuild(layout)
    assemble.detect_titles(layout)
    boxes = [tuple(s["bbox"]) for s in segments]
    report = assemble.coverage(layout, image, boxes)
    report.update(
        {
            "source": os.path.abspath(image_path),
            "engine": engine_name,
            "layout_seconds": round(layout_seconds, 1),
            "ocr_seconds": round(ocr_seconds, 1),
            "total_seconds": round(time.time() - started, 1),
        }
    )
    if hasattr(engine, "stats"):
        report["engine_stats"] = engine.stats()

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = assemble.save_outputs(layout, out_dir, image=image, page_label=page_label)
    overlay = out_dir / "overlay.jpg"
    layout_mod.render_layout(image, layout, str(overlay))
    paths["overlay"] = str(overlay)

    # 可疑段落清单：把简体字/超长/切块重识别的段落裁图存下来，方便人工核对
    review_dir = out_dir / "review"
    flagged = [s for s in segments if (s.get("flags") or []) and (s.get("text") or "").strip()]
    if flagged:
        review_dir.mkdir(exist_ok=True)
        lines = ["# 需人工核对段落\n"]
        for s in flagged:
            x0, y0, x1, y1 = [int(v) for v in s["bbox"]]
            crop = image[y0:y1, x0:x1]
            name = f'{s["id"]}.png'
            cv2.imwrite(str(review_dir / name), crop)
            lines.append(
                f'- `{s["id"]}` 位置({x0},{y0})-({x1},{y1}) 标记 {s.get("flags")}\n\n'
                f'  {s.get("text", "")[:200]}\n'
            )
        (review_dir / "REVIEW.md").write_text("\n".join(lines), encoding="utf-8")
        report["flagged_segments"] = len(flagged)
        paths["review"] = str(review_dir / "REVIEW.md")

    # 文章级重组（DeepSeek 文本模型；失败不影响版面级结果）
    if regroup:
        try:
            from .articles import ArticleGrouper, regroup as do_regroup, to_markdown

            grouper = ArticleGrouper()
            if grouper.available:
                grouped = do_regroup(layout, grouper)
                (out_dir / "articles.json").write_text(
                    json.dumps(grouped, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                (out_dir / "articles.md").write_text(
                    to_markdown(grouped, page_label), encoding="utf-8"
                )
                paths["articles"] = str(out_dir / "articles.md")
                report["articles"] = len(grouped["articles"])
                report["article_coverage"] = grouped["coverage"]
            else:
                report["regroup_error"] = grouper.error
        except Exception as exc:
            report["regroup_error"] = str(exc)

    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    paths["report"] = str(report_path)

    print(
        f"[done] chars={report['chars']} empty={report['segments_empty']} "
        f"coverage={report['ink_bbox_coverage']:.2%} "
        f"ocr={ocr_seconds:.1f}s total={report['total_seconds']:.1f}s"
    )
    return {"paths": paths, "report": report, "layout": layout}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="版面优先的古报纸 OCR（v2）")
    parser.add_argument("images", nargs="+", help="页面图片路径")
    parser.add_argument("--out", default="out", help="输出目录")
    parser.add_argument("--engine", default="qwen", choices=["qwen", "local"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--label", default="")
    parser.add_argument("--gap-factor", type=float, default=0.45)
    parser.add_argument("--min-gap", type=int, default=10)
    parser.add_argument("--no-regroup", action="store_true", help="跳过文章级重组")
    args = parser.parse_args(argv)

    out_root = Path(args.out)
    for index, image_path in enumerate(args.images, 1):
        stem = Path(image_path).stem
        page_dir = out_root / stem
        label = args.label or stem
        if len(args.images) > 1:
            label = f"{args.label or ''} {index}".strip()
        run_page(
            image_path,
            page_dir,
            engine_name=args.engine,
            workers=args.workers,
            page_label=label,
            gap_factor=args.gap_factor,
            min_gap=args.min_gap,
            regroup=not args.no_regroup,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

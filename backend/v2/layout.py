"""版面检测与结构重建。

输入整页图像，输出带阅读顺序的 region / column / segment 树：
page -> regions（版面树叶子） -> columns（竖栏或横排行组） -> segments（单栏/单行 OCR 单元）

所有坐标使用原图像素坐标，左上角为原点。
阅读方向默认 vertical-rtl：先上后下、栏内从上到下、栏序从右到左。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

Box = Tuple[int, int, int, int]  # x0, y0, x1, y1


# --------------------------------------------------------------------------- #
# 检测
# --------------------------------------------------------------------------- #

_DETECTOR = None


def _get_detector():
    """RapidOCR DB 检测器单例。

    只用 det：它能把竖排报纸切成"竖条"（一栏一段），比整页识别可靠。
    """
    global _DETECTOR
    if _DETECTOR is None:
        from rapidocr_onnxruntime import RapidOCR

        _DETECTOR = RapidOCR()
    return _DETECTOR


def detect_boxes(
    image: np.ndarray, tile: int = 1100, overlap: int = 120
) -> List[Box]:
    """分块检测文字框。

    整页检测在大报上会把多栏甚至多篇文章合并成一个框；
    分块后每块只包含局部版面，检测框更可靠，也能提高小字检出率。
    """
    h, w = image.shape[:2]
    if max(h, w) <= tile:
        return _detect_region(image, (0, 0))
    boxes: List[Box] = []
    step = max(64, tile - overlap)
    for y in range(0, h, step):
        for x in range(0, w, step):
            crop = image[y : min(h, y + tile), x : min(w, x + tile)]
            if crop.shape[0] < 60 or crop.shape[1] < 60:
                continue
            boxes.extend(_detect_region(crop, (x, y)))
    return _dedupe(boxes)


def _detect_region(image: np.ndarray, offset: Tuple[int, int]) -> List[Box]:
    detector = _get_detector()
    result, _ = detector(image, use_det=True, use_rec=False, use_cls=False)
    ox, oy = offset
    boxes: List[Box] = []
    for item in result or []:
        pts = item[0]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x0, y0 = int(round(min(xs))) + ox, int(round(min(ys))) + oy
        x1, y1 = int(round(max(xs))) + ox, int(round(max(ys))) + oy
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        boxes.append((x0, y0, x1, y1))
    return boxes


def _dedupe(boxes: Sequence[Box]) -> List[Box]:
    kept: List[Box] = []
    for b in sorted(boxes, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1])):
        area = max(1, (b[2] - b[0]) * (b[3] - b[1]))
        duplicate = False
        for k in kept:
            ix = max(0, min(b[2], k[2]) - max(b[0], k[0]))
            iy = max(0, min(b[3], k[3]) - max(b[1], k[1]))
            if ix * iy > area * 0.6:
                duplicate = True
                break
        if not duplicate:
            kept.append(b)
    return kept


def box_area(b: Box) -> int:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def box_ink_ratio(image: np.ndarray, b: Box) -> float:
    x0, y0, x1, y1 = b
    crop = image[max(0, y0) : y1, max(0, x0) : x1]
    if crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return float(ink.mean() / 255.0)


def estimate_font_size(image: np.ndarray, b: Box) -> float:
    """用连通域高度中位数估计字号（像素）。竖排时字高≈栏宽，横排时≈连通域高。"""
    x0, y0, x1, y1 = b
    crop = image[max(0, y0) : y1, max(0, x0) : x1]
    if crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    heights = []
    for i in range(1, count):
        _, _, w, h, area = stats[i]
        if area < 12 or h < 5 or w < 2:
            continue
        if h > 120 or w > 120:
            continue
        heights.append(h)
    if not heights:
        return float(min(b[2] - b[0], b[3] - b[1]))
    return float(np.median(heights))


# --------------------------------------------------------------------------- #
# XY-cut 版面树
# --------------------------------------------------------------------------- #


def _merged_intervals(boxes: Sequence[Box], axis: int) -> List[List[int]]:
    lo, hi = (0, 2) if axis == 0 else (1, 3)
    intervals = sorted((b[lo], b[hi]) for b in boxes)
    merged: List[List[int]] = []
    for a, b in intervals:
        if merged and a <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def _largest_gap(boxes: Sequence[Box], axis: int) -> Tuple[int, int, int]:
    merged = _merged_intervals(boxes, axis)
    best = (0, 0, 0)
    for i in range(len(merged) - 1):
        start, end = merged[i][1], merged[i + 1][0]
        if end - start > best[0]:
            best = (end - start, start, end)
    return best


def xycut(
    boxes: Sequence[Box],
    char_size: float,
    *,
    gap_factor: float = 0.45,
    min_gap: int = 10,
    depth: int = 0,
    max_depth: int = 12,
) -> Dict:
    """递归 XY-cut。返回树；叶子节点含 boxes。

    竖排页面：x 方向切分时右子先读，y 方向切分时上子先读。
    """
    if len(boxes) <= 1 or depth >= max_depth:
        return {"boxes": list(boxes)}
    threshold = max(min_gap, char_size * gap_factor)
    gap_x = _largest_gap(boxes, 0)
    gap_y = _largest_gap(boxes, 1)
    axis = 0
    best = gap_x
    if gap_y[0] > gap_x[0]:
        axis, best = 1, gap_y
    if best[0] < threshold:
        return {"boxes": list(boxes)}
    _, start, end = best
    mid = (start + end) / 2.0
    if axis == 0:
        first = [b for b in boxes if (b[0] + b[2]) / 2 >= mid]   # 右
        second = [b for b in boxes if (b[0] + b[2]) / 2 < mid]   # 左
    else:
        first = [b for b in boxes if (b[1] + b[3]) / 2 < mid]    # 上
        second = [b for b in boxes if (b[1] + b[3]) / 2 >= mid]  # 下
    if not first or not second:
        return {"boxes": list(boxes)}
    children = [
        xycut(first, char_size, gap_factor=gap_factor, min_gap=min_gap, depth=depth + 1, max_depth=max_depth),
        xycut(second, char_size, gap_factor=gap_factor, min_gap=min_gap, depth=depth + 1, max_depth=max_depth),
    ]
    return {
        "axis": "x" if axis == 0 else "y",
        "split": mid,
        "children": children,
    }


def tree_leaves(node: Dict) -> List[Dict]:
    if "children" not in node:
        return [node]
    leaves: List[Dict] = []
    for child in node["children"]:
        leaves.extend(tree_leaves(child))
    return leaves


# --------------------------------------------------------------------------- #
# 列 / 行聚类
# --------------------------------------------------------------------------- #


def _cluster_rows_by_center(
    boxes: Sequence[Box], char_size: float
) -> List[List[Box]]:
    """按 y 中心聚类成横排行。"""
    center_key = lambda b: (b[1] + b[3]) / 2.0
    order = sorted(boxes, key=center_key)
    groups: List[List[Box]] = []
    last_center = None
    for b in order:
        cy = center_key(b)
        if groups and last_center is not None and cy - last_center <= char_size * 0.7:
            groups[-1].append(b)
        else:
            groups.append([b])
        last_center = cy
    return groups


def _cluster_columns_by_center(
    boxes: Sequence[Box], col_width: float
) -> List[List[Box]]:
    """按 x 中心聚类成竖栏。

    不用区间重叠聚类：广告/大标题的宽检测框会横跨多栏，把整页串成一栏。
    策略：先用窄框（正常栏宽）的中心定列，再把宽框分配给与其重叠最多的列。
    """
    narrow = [b for b in boxes if (b[2] - b[0]) <= col_width * 1.6]
    wide = [b for b in boxes if (b[2] - b[0]) > col_width * 1.6]
    if not narrow:
        narrow, wide = list(boxes), []

    centers = sorted(((b[0] + b[2]) / 2.0, b) for b in narrow)
    groups: List[Dict] = []
    for cx, b in centers:
        if groups and cx - groups[-1]["centers"][-1] <= col_width * 0.32:
            groups[-1]["centers"].append(cx)
            groups[-1]["boxes"].append(b)
        else:
            groups.append({"centers": [cx], "boxes": [b]})

    for b in wide:
        best = None
        best_overlap = 0
        for g in groups:
            gx0 = min(x[0] for x in g["boxes"])
            gx1 = max(x[2] for x in g["boxes"])
            overlap = min(b[2], gx1) - max(b[0], gx0)
            if overlap > best_overlap:
                best_overlap = overlap
                best = g
        if best is not None and best_overlap > (b[2] - b[0]) * 0.35:
            best["boxes"].append(b)
        else:
            groups.append({"centers": [(b[0] + b[2]) / 2.0], "boxes": [b]})
    return [g["boxes"] for g in groups]


def _merge_intervals(vals: List[Tuple[int, int]], tol: int) -> List[Tuple[int, int]]:
    out: List[List[int]] = []
    for a, b in sorted(vals):
        if out and a <= out[-1][1] + tol:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


# --------------------------------------------------------------------------- #
# 构建带顺序的版面
# --------------------------------------------------------------------------- #


@dataclass
class Segment:
    id: str
    bbox: Box
    orientation: str          # vertical | horizontal
    font_size: float
    is_title: bool = False
    text: str = ""
    confidence: float = 0.0
    engine: str = ""
    region_index: int = 0
    column_index: int = 0
    line_index: int = 0
    reading_order: int = 0

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["bbox"] = list(self.bbox)
        return d


@dataclass
class Column:
    index: int
    bbox: Box
    orientation: str
    segments: List[Segment] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(s.text for s in self.segments if s.text.strip())

    def to_dict(self) -> Dict:
        return {
            "index": self.index,
            "bbox": list(self.bbox),
            "orientation": self.orientation,
            "segment_ids": [s.id for s in self.segments],
            "segments": [s.to_dict() for s in self.segments],
            "text": self.text,
        }


@dataclass
class Region:
    index: int
    bbox: Box
    columns: List[Column] = field(default_factory=list)
    kind: str = "text"        # text | title | ad | image

    @property
    def text(self) -> str:
        parts = []
        for col in self.columns:
            if col.text.strip():
                parts.append(col.text)
        return "\n".join(parts)

    def to_dict(self) -> Dict:
        return {
            "index": self.index,
            "bbox": list(self.bbox),
            "kind": self.kind,
            "columns": [c.to_dict() for c in self.columns],
            "text": self.text,
        }


def _bbox_of(boxes: Sequence[Box]) -> Box:
    return (
        int(min(b[0] for b in boxes)),
        int(min(b[1] for b in boxes)),
        int(max(b[2] for b in boxes)),
        int(max(b[3] for b in boxes)),
    )


def _is_title(text: str, font_size: float, median_font: float) -> bool:
    if not text.strip():
        return False
    compact = "".join(ch for ch in text if not ch.isspace())
    if font_size >= median_font * 1.45 and len(compact) <= 22:
        return True
    if font_size >= median_font * 1.25 and len(compact) <= 10:
        return True
    return False


def build_layout_flat(
    image: np.ndarray,
    boxes: Optional[Sequence[Box]] = None,
    *,
    direction: str = "vertical-rtl",
) -> Dict:
    """扁平列序版面：检测段不跨段拼接，按物理列顺序输出。

    这是 v2 的默认策略。相比"先猜文章块再拼"，
    它对复杂版面的容错更高：最多是分段，不会把两篇的句子绞在一起。
    """
    if boxes is None:
        boxes = detect_boxes(image)
    if not boxes:
        return {"regions": [], "segments": [], "runs": [], "regions_tree": {}, "median_font": 0}

    filtered = [
        b
        for b in boxes
        if box_area(b) >= 60 and box_ink_ratio(image, b) >= 0.01
    ]
    boxes = filtered or list(boxes)
    separators = detect_separators(image)
    boxes = split_boxes_by_separators(boxes, separators)

    fonts = [estimate_font_size(image, b) for b in boxes]
    median_font = float(np.median(fonts)) if fonts else 0.0

    vertical = [b for b in boxes if (b[3] - b[1]) >= (b[2] - b[0]) * 1.3]
    horizontal = [b for b in boxes if b not in vertical]
    widths = [b[2] - b[0] for b in vertical] or [b[2] - b[0] for b in boxes]
    col_width = float(np.median(widths)) if widths else 20.0

    # ---- 物理列分桶：按 x 中心，容差半个栏宽 --------------------------- #
    def center_x(b: Box) -> float:
        return (b[0] + b[2]) / 2.0

    ordered = sorted(vertical, key=center_x)
    buckets: List[Dict] = []
    for b in ordered:
        cx = center_x(b)
        if buckets and cx - buckets[-1]["last"] <= col_width * 0.45:
            buckets[-1]["boxes"].append(b)
            buckets[-1]["last"] = cx
        else:
            buckets.append({"last": cx, "boxes": [b]})
    # 桶按位置从右到左
    buckets.sort(key=lambda g: -float(np.mean([center_x(b) for b in g["boxes"]])))

    vertical_groups: List[List[Box]] = []
    for g in buckets:
        group = sorted(g["boxes"], key=lambda b: b[1])
        vertical_groups.append(group)

    # ---- 横排行：按 y 聚行，行内右起左行 ------------------------------- #
    horizontal_rows: List[List[Box]] = []
    if horizontal:
        rows = _cluster_rows_by_center(horizontal, col_width)
        for row in rows:
            horizontal_rows.append(sorted(row, key=lambda b: -center_x(b)))
    horizontal_rows.sort(key=lambda r: _bbox_of(r)[1])

    # ---- 组装 region：每个物理列一个 region，横排行各成一个 region ----- #
    specs: List[Dict] = []
    for group in vertical_groups:
        specs.append({"columns": [{"boxes": group}], "horizontal": False})
    for row in horizontal_rows:
        specs.append({"columns": [{"boxes": row}], "horizontal": True})
    specs.sort(
        key=lambda s: (
            _bbox_of([c["boxes"][0] for c in s["columns"]])[1],
            -np.mean([center_x(b) for c in s["columns"] for b in c["boxes"]]),
        )
    )

    regions: List[Region] = []
    all_segments: List[Segment] = []
    order = 0
    for r_idx, spec in enumerate(specs):
        columns: List[Column] = []
        region_boxes: List[Box] = []
        for c_idx, crect in enumerate(spec["columns"]):
            group = crect["boxes"]
            orientation = "horizontal" if spec["horizontal"] else "vertical"
            col = Column(index=c_idx, bbox=_bbox_of(group), orientation=orientation)
            for s_idx, b in enumerate(group):
                seg = Segment(
                    id=f"r{r_idx:03d}c{c_idx:02d}s{s_idx:02d}",
                    bbox=b,
                    orientation=orientation,
                    font_size=estimate_font_size(image, b),
                    region_index=r_idx,
                    column_index=c_idx,
                    line_index=s_idx,
                    reading_order=order,
                )
                order += 1
                col.segments.append(seg)
                all_segments.append(seg)
                region_boxes.append(b)
            columns.append(col)
        regions.append(Region(index=r_idx, bbox=_bbox_of(region_boxes), columns=columns))

    return {
        "regions": [r.to_dict() for r in regions],
        "segments": [s.to_dict() for s in all_segments],
        "regions_tree": {},
        "runs": [],
        "median_font": median_font,
        "char_size": col_width,
    }


def _estimate_grid(ink_band: np.ndarray) -> Tuple[int, int, float]:
    """估计竖排栏距与相位。

    民国铅排报纸是规则栅格，同版栏距固定；用自相关找周期，
    再找让"栏间空隙"墨迹最少的相位。返回 (pitch, offset, strength)。
    """
    profile = ink_band.sum(axis=0).astype(np.float64)
    if profile.size < 200 or profile.sum() < 50:
        return 0, 0, 0.0
    centered = profile - profile.mean()
    autocorr = np.correlate(centered, centered, "full")[len(centered) - 1 :]
    if autocorr[0] <= 0:
        return 0, 0, 0.0
    autocorr = autocorr / autocorr[0]
    best_pitch, best_score = 0, 0.0
    for pitch in range(22, 48):
        score = autocorr[pitch] + 0.35 * (
            autocorr[2 * pitch] if 2 * pitch < len(autocorr) else 0
        )
        if score > best_score:
            best_score, best_pitch = score, pitch
    if best_pitch == 0:
        return 0, 0, 0.0
    # 相位：让栏间空隙处墨迹最少
    scores = []
    for offset in range(best_pitch):
        gaps = range(offset + best_pitch - 1, profile.size, best_pitch)
        scores.append(sum(profile[g] for g in gaps if 0 <= g < profile.size))
    offset = int(np.argmin(scores))
    strength = float(autocorr[best_pitch])
    return best_pitch, offset, strength


def build_layout_grid(
    image: np.ndarray,
    *,
    min_pitch: int = 22,
    max_pitch: int = 60,
) -> Dict:
    """栅格切栏版式（v3）：横线分带 + 每带自相关估栏距 + 整栏裁切。

    对民国报纸的规则铅排最有效：一栏就是一次 OCR 调用，
    栏内顺序由模型保证，栏间顺序由几何保证，不需要猜文章边界。
    """
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    separators = detect_separators(image)

    # 横线分带
    boundary_ys = sorted(
        {
            int(y)
            for (y, x0, x1) in separators.get("h", [])
            if (x1 - x0) > w * 0.18 and h * 0.005 < y < h * 0.995
        }
    )
    edges = [0]
    for y in boundary_ys + [h]:
        if y - edges[-1] >= 24:
            edges.append(y)
    if edges[-1] != h:
        edges.append(h)
    bands = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]

    regions: List[Region] = []
    all_segments: List[Segment] = []
    order = 0
    meta_bands = []

    for b_idx, (y0, y1) in enumerate(bands):
        band_ink = ink[y0:y1]
        if band_ink.size == 0 or (band_ink > 0).mean() < 0.005:
            continue
        pitch, offset, strength = _estimate_grid(band_ink)

        # 判定竖排/横排：沿一个方向做形态学闭运算，
        # 竖排会把整栏连成细长条（高宽比大），横排会连成扁平条。
        def closed_aspect(kernel: Tuple[int, int]) -> float:
            closed = cv2.morphologyEx(
                (band_ink > 0).astype(np.uint8) * 255,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_RECT, kernel),
            )
            count, _, stats, _ = cv2.connectedComponentsWithStats(closed, 8)
            ratios = [
                s[3] / max(1, s[2])
                for s in stats[1:]
                if s[4] > 30
            ]
            return float(np.median(ratios)) if ratios else 0.0

        v_aspect = closed_aspect((1, 9))
        h_aspect = closed_aspect((9, 1))
        vertical = v_aspect >= 1.5 and v_aspect > h_aspect and pitch >= min_pitch

        columns: List[Column] = []
        if vertical:
            # 先算所有栏的墨迹密度，过滤版框/空白/插图栏
            fills = []
            xx = offset
            while xx + pitch <= w:
                band_col = band_ink[:, xx : xx + pitch]
                fills.append(float((band_col > 0).mean()) if band_col.size else 0.0)
                xx += pitch
            median_fill = float(np.median(fills)) if fills else 0.0

            # 每栏的字号（连通域高度中位数）；大标题会跨多个栅格列，
            # 必须把相邻的大字号栏合并，否则标题被切碎。
            comp_count, _, comp_stats, comp_cent = cv2.connectedComponentsWithStats(
                (band_ink > 0).astype(np.uint8), 8
            )
            col_sizes: Dict[int, List[int]] = {}
            large_extents: Dict[int, List[Tuple[int, int]]] = {}
            for ci in range(1, comp_count):
                x, y, cw, ch, area = comp_stats[ci]
                if area < 30 or ch < 6 or ch > 200:
                    continue
                cx = int(comp_cent[ci][0])
                slot = (cx - offset) // pitch
                if slot >= 0:
                    col_sizes.setdefault(int(slot), []).append(int(ch))
                    if ch >= pitch * 1.35 and cw > pitch * 0.8:
                        large_extents.setdefault(int(slot), []).append(
                            (int(x), int(x + cw))
                        )
            sizes = {
                slot: float(np.median(vals)) for slot, vals in col_sizes.items() if vals
            }
            large_threshold = pitch * 1.35

            k = 0
            slot = 0
            while offset + slot * pitch + pitch <= w:
                x_start = offset + slot * pitch
                x_end = x_start + pitch
                size = sizes.get(slot, 0.0)
                is_large = size >= large_threshold
                # 大标题的字宽大于栏距，按实际字宽扩展裁剪框，
                # 否则大字会被栏切线切掉半边，识别必错。
                if is_large and slot in large_extents:
                    lo = min(e[0] for e in large_extents[slot])
                    hi = max(e[1] for e in large_extents[slot])
                    x_start = max(0, min(x_start, lo - 2))
                    x_end = min(w, max(x_end, hi + 2))
                band_col = band_ink[:, x_start:x_end]
                fill = float((band_col > 0).mean()) if band_col.size else 0.0
                if fill >= max(0.008, median_fill * 0.25):
                    bbox = (x_start, y0, min(w - 1, x_end - 1), y1 - 1)
                    seg = Segment(
                        id=f"r{b_idx:02d}c{k:02d}s00",
                        bbox=bbox,
                        orientation="vertical",
                        font_size=float(max(size, pitch * 0.8)),
                        region_index=b_idx,
                        column_index=k,
                        line_index=0,
                        reading_order=order,
                    )
                    col = Column(index=k, bbox=bbox, orientation="vertical", segments=[seg])
                    columns.append(col)
                    all_segments.append(seg)
                    order += 1
                slot += 1
                k += 1
            # 大标题列会覆盖相邻的窄栏；去掉被大列覆盖的窄栏，避免重复
            def covered_area(a: Box, b: Box) -> float:
                ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
                iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
                return ix * iy

            kept: List[Column] = []
            for col in sorted(
                columns, key=lambda c: -(c.bbox[2] - c.bbox[0]) * (c.bbox[3] - c.bbox[1])
            ):
                area = max(1, (col.bbox[2] - col.bbox[0]) * (col.bbox[3] - col.bbox[1]))
                if any(covered_area(col.bbox, k.bbox) > area * 0.6 for k in kept):
                    continue
                kept.append(col)
            columns = sorted(kept, key=lambda c: -c.bbox[2])  # 右 -> 左
            for idx, col in enumerate(columns):
                col.index = idx
                for seg in col.segments:
                    seg.column_index = idx
                    seg.id = f"r{b_idx:02d}c{idx:02d}s00"
            meta_bands.append({"y0": y0, "y1": y1, "orientation": "vertical",
                               "pitch": pitch, "offset": offset, "strength": round(strength, 2)})
        else:
            # 横排：用检测框按行聚，行内右起左行
            band_boxes = [
                b for b in detect_boxes(image[y0:y1, :]) if 0 < b[3] - b[1]
            ]
            band_boxes = [(b[0], b[1] + y0, b[2], b[3] + y0) for b in band_boxes]
            rows = _cluster_rows_by_center(band_boxes, max(10.0, (y1 - y0) / 40.0))
            rows.sort(key=lambda r: _bbox_of(r)[1])
            for k, row in enumerate(rows):
                row.sort(key=lambda b: -(b[0] + b[2]))
                bbox = _bbox_of(row)
                segs = []
                for s_i, b in enumerate(row):
                    seg = Segment(
                        id=f"r{b_idx:02d}c{k:02d}s{s_i:02d}",
                        bbox=b,
                        orientation="horizontal",
                        font_size=estimate_font_size(image, b),
                        region_index=b_idx,
                        column_index=k,
                        line_index=s_i,
                        reading_order=order,
                    )
                    order += 1
                    segs.append(seg)
                    all_segments.append(seg)
                columns.append(Column(index=k, bbox=bbox, orientation="horizontal", segments=segs))
            meta_bands.append({"y0": y0, "y1": y1, "orientation": "horizontal",
                               "pitch": pitch, "offset": offset, "strength": round(strength, 2)})

        if columns:
            regions.append(
                Region(
                    index=len(regions),
                    bbox=_bbox_of([c.bbox for c in columns]),
                    columns=columns,
                )
            )

    for idx, region in enumerate(regions):
        region.index = idx
        for col in region.columns:
            for seg in col.segments:
                seg.region_index = idx

    return {
        "regions": [r.to_dict() for r in regions],
        "segments": [s.to_dict() for s in all_segments],
        "regions_tree": {},
        "runs": [],
        "bands": meta_bands,
        "median_font": float(np.median([s.font_size for s in all_segments])) if all_segments else 0,
        "char_size": float(np.median([s.font_size for s in all_segments])) if all_segments else 0,
    }


def _band_orientation(band_ink: np.ndarray) -> str:
    """竖排会把竖向闭运算后的连通域拉成长条；横排则相反。"""

    def aspect(kernel: Tuple[int, int]) -> float:
        closed = cv2.morphologyEx(
            (band_ink > 0).astype(np.uint8) * 255,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, kernel),
        )
        count, _, stats, _ = cv2.connectedComponentsWithStats(closed, 8)
        ratios = [s[3] / max(1, s[2]) for s in stats[1:] if s[4] > 30]
        return float(np.median(ratios)) if ratios else 0.0

    v_aspect = aspect((1, 9))
    h_aspect = aspect((9, 1))
    return "vertical" if v_aspect >= 1.5 and v_aspect > h_aspect else "horizontal"


def _column_char_size(
    ink: np.ndarray, x0: int, x1: int, y0: int, y1: int
) -> float:
    """估一条栏内的字号（连通域高度中位数）。大标题栏会明显大于正文。"""
    strip = ink[y0:y1, x0:x1]
    if strip.size == 0:
        return 0.0
    count, _, stats, _ = cv2.connectedComponentsWithStats((strip > 0).astype(np.uint8), 8)
    heights = [
        int(s[3])
        for s in stats[1:]
        if s[4] > 20 and 6 <= s[3] <= 160 and s[2] <= strip.shape[1] * 1.8
    ]
    # 用 75 分位而不是中位数：标题栏里混有标点/小字连通域，
    # 中位数会被拉低，导致大标题又被切碎。
    return float(np.percentile(heights, 90)) if heights else 0.0


def _column_blocks(
    ink: np.ndarray,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    gap: float,
    min_h: float,
) -> List[Tuple[int, int]]:
    """把一条竖栏按纵向空白切成文本块。

    竖排文字的字间距很小；出现明显空白（≥ gap）说明换段/换篇。
    这一步是阅读顺序正确的关键：不能把一个横带内的整栏当成一整段。
    """
    strip = ink[y0:y1, x0:x1]
    if strip.size == 0:
        return []
    profile = strip.sum(axis=1) / 255.0
    active = profile > 2
    runs: List[List[int]] = []
    start = None
    for i, flag in enumerate(active):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append([start + y0, i + y0])
            start = None
    if start is not None:
        runs.append([start + y0, y1])
    merged: List[List[int]] = []
    for a, b in runs:
        if merged and a - merged[-1][1] < gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged if b - a >= min_h]


def _horizontal_rows(
    image: np.ndarray, y0: int, y1: int
) -> List[List[Box]]:
    """横排区域：检测框按行聚，行内右起左行。"""
    boxes = [
        (b[0], b[1] + y0, b[2], b[3] + y0)
        for b in detect_boxes(image[y0:y1, :])
        if b[3] > b[1]
    ]
    if not boxes:
        return []
    rows = _cluster_rows_by_center(boxes, max(10.0, (y1 - y0) / 40.0))
    rows.sort(key=lambda r: _bbox_of(r)[1])
    for row in rows:
        row.sort(key=lambda b: -(b[0] + b[2]))
    return rows


def build_layout_blocks(image: np.ndarray) -> Dict:
    """v4 阅读顺序引擎：物理栏优先 + 栏内文本块。

    1. 横线把页面分成带，再按方向合并成"竖排区 / 横排区"；
    2. 竖排区用全页统一栅格建物理栏（跨横线不断栏）；
    3. 每栏按纵向空白切成文本块；
    4. 顺序：竖排区内 栏从右到左，栏内块从上到下；区域从上到下。

    这修复了 v3 的根因：v3 是"横带优先"，会让跨横线的文章在换栏时串序。
    """
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    separators = detect_separators(image)

    # ---- 横线分带，再按方向合并 ---------------------------------------- #
    boundary_ys = sorted(
        {
            int(y)
            for (y, x0, x1) in separators.get("h", [])
            if (x1 - x0) > w * 0.18 and h * 0.005 < y < h * 0.995
        }
    )
    edges = [0]
    for y in boundary_ys + [h]:
        if y - edges[-1] >= 24:
            edges.append(y)
    if edges[-1] != h:
        edges.append(h)
    raw_bands = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]

    zones: List[Dict] = []
    for y0, y1 in raw_bands:
        band_ink = ink[y0:y1]
        if band_ink.size == 0 or (band_ink > 0).mean() < 0.005:
            continue
        orientation = _band_orientation(band_ink)
        if zones and zones[-1]["orientation"] == orientation:
            zones[-1]["y1"] = y1
        else:
            zones.append({"y0": y0, "y1": y1, "orientation": orientation})

    regions: List[Region] = []
    all_segments: List[Segment] = []
    order = 0
    zone_meta = []

    for z_idx, zone in enumerate(zones):
        y0, y1 = zone["y0"], zone["y1"]
        zone_ink = ink[y0:y1]
        columns: List[Column] = []

        if zone["orientation"] == "vertical":
            pitch, offset, strength = _estimate_grid(zone_ink)
            if pitch < 18:
                continue
            gap_base = max(16.0, pitch * 0.72)
            min_h_base = max(10.0, pitch * 0.45)
            raw_blocks: List[Dict] = []

            # 大标题字宽常大于栏距，必须按实际字宽扩展，否则会被栅格切成两半。
            comp_count, _, comp_stats, comp_cent = cv2.connectedComponentsWithStats(
                (zone_ink > 0).astype(np.uint8), 8
            )
            large_ext: Dict[int, List[Tuple[int, int]]] = {}
            for ci in range(1, comp_count):
                cx0, cy0, cw, ch, area = comp_stats[ci]
                if area < 30 or ch < 6 or ch > 200 or cw <= pitch * 0.8:
                    continue
                if ch >= pitch * 1.35:
                    slot = int((comp_cent[ci][0] - offset) // pitch)
                    if slot >= 0:
                        large_ext.setdefault(slot, []).append((int(cx0), int(cx0 + cw)))

            covered_until = 0
            x = offset
            while x + pitch <= w:
                if x < covered_until:
                    x += pitch
                    continue
                slot = int((x - offset) // pitch)
                x_start, x_end = x, min(w, x + pitch)
                if slot in large_ext:
                    lo = min(e[0] for e in large_ext[slot])
                    hi = max(e[1] for e in large_ext[slot])
                    x_start = max(0, min(x_start, lo - 2))
                    x_end = min(w, max(x_end, hi + 2))
                    covered_until = x_end
                char_size = _column_char_size(ink, x_start, x_end, y0, y1)
                if char_size >= pitch * 1.5:
                    # 标题栏：只取"大字号连通域"的纵向范围，避免把整页都并进来
                    # 先找这一栏里最大的字形高度，只保留接近该高度的连通域，
                    # 避免正文里粘连的双字把整栏并成一块。
                    max_h = 0
                    for ci in range(1, comp_count):
                        cx0, cy0, cw, ch, area = comp_stats[ci]
                        if ch > 200 or area < 30 or cw < pitch * 0.5:
                            continue
                        cxc = comp_cent[ci][0]
                        if x_start - pitch < cxc < x_end + pitch:
                            max_h = max(max_h, int(ch))
                    intervals: List[List[int]] = []
                    for ci in range(1, comp_count):
                        cx0, cy0, cw, ch, area = comp_stats[ci]
                        if ch < max(max_h * 0.75, pitch * 1.35) or ch > 200 or area < 30 or cw < pitch * 0.5:
                            continue
                        cxc = comp_cent[ci][0]
                        if x_start - pitch < cxc < x_end + pitch:
                            intervals.append([int(y0 + cy0), int(y0 + cy0 + ch)])
                    intervals.sort()
                    merged_iv: List[List[int]] = []
                    for a, b in intervals:
                        if merged_iv and a - merged_iv[-1][1] < pitch * 2:
                            merged_iv[-1][1] = max(merged_iv[-1][1], b)
                        else:
                            merged_iv.append([a, b])
                    for a, b in merged_iv:
                        raw_blocks.append(
                            {
                                "bbox": (
                                    int(x_start),
                                    int(a),
                                    int(min(w - 1, x_end - 1)),
                                    int(b),
                                )
                            }
                        )
                    else:
                        strip = ink[y0:y1, x_start:x_end]
                        rows = np.where((strip > 0).sum(axis=1) > 2)[0]
                        if rows.size:
                            raw_blocks.append(
                                {
                                    "bbox": (
                                        int(x_start),
                                        int(y0 + rows[0]),
                                        int(min(w - 1, x_end - 1)),
                                        int(y0 + rows[-1]),
                                    )
                                }
                            )
                else:
                    col_gap = max(gap_base, char_size * 1.25) if char_size else gap_base
                    col_min = max(min_h_base, char_size * 0.55) if char_size else min_h_base
                    for ya, yb in _column_blocks(ink, x_start, x_end, y0, y1, col_gap, col_min):
                        raw_blocks.append(
                            {"bbox": (int(x_start), int(ya), int(min(w - 1, x_end - 1)), int(yb))}
                        )
                x += pitch

            # 去掉被更大的块覆盖的重复块（标题栏扩展后常与相邻窄栏重叠）
            def _cover(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
                ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
                iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
                area = max(1, (a[2] - a[0]) * (a[3] - a[1]))
                return (ix * iy) / area

            kept_blocks: List[Dict] = []
            for blk in sorted(
                raw_blocks,
                key=lambda b: -((b["bbox"][2] - b["bbox"][0]) * (b["bbox"][3] - b["bbox"][1])),
            ):
                if any(_cover(blk["bbox"], k["bbox"]) > 0.6 for k in kept_blocks):
                    continue
                kept_blocks.append(blk)
            raw_blocks = kept_blocks

            # 第一步：按块中心 y 聚类成"文章行带"。
            # 用中心而不是区间重叠：跨整页的长栏块（区间会覆盖所有带）
            # 不会把上下两带粘在一起；时评与下面的电讯会自然分开。
            if raw_blocks:
                # 行距用字符/栏宽尺度，不用块高中位数：
                # 长栏目会让中位数失真，把整页聚成一行。
                row_gap = max(40.0, pitch * 2.5)
                raw_blocks.sort(key=lambda b: (b["bbox"][1] + b["bbox"][3]) / 2)
                bands: List[List[Dict]] = []
                last_center = None
                for blk in raw_blocks:
                    cy = (blk["bbox"][1] + blk["bbox"][3]) / 2
                    if bands and last_center is not None and cy - last_center <= row_gap:
                        bands[-1].append(blk)
                    else:
                        bands.append([blk])
                    last_center = cy
            else:
                bands = []

            # 第二步：带内按 x 聚成竖栏，栏从右到左；栏内块从上到下。
            # 每个"文章行带"独立成一个 region，避免把带与带按整栏串起来。
            for band in bands:
                col_groups: List[List[Dict]] = []
                for blk in sorted(band, key=lambda b: -(b["bbox"][0] + b["bbox"][2])):
                    bx0, _, bx1, _ = blk["bbox"]
                    placed = False
                    for group in col_groups:
                        gx0 = min(b["bbox"][0] for b in group)
                        gx1 = max(b["bbox"][2] for b in group)
                        overlap = min(bx1, gx1) - max(bx0, gx0)
                        span = min(bx1 - bx0, gx1 - gx0)
                        if span > 0 and overlap >= span * 0.5:
                            group.append(blk)
                            placed = True
                            break
                    if not placed:
                        col_groups.append([blk])
                col_groups.sort(key=lambda g: -max(b["bbox"][2] for b in g))

                band_columns: List[Column] = []
                for k, group in enumerate(col_groups):
                    group.sort(key=lambda b: b["bbox"][1])
                    segs: List[Segment] = []
                    for b_idx, blk in enumerate(group):
                        seg = Segment(
                            id=f"z{z_idx:02d}r{len(regions):02d}c{k:03d}b{b_idx:02d}",
                            bbox=blk["bbox"],
                            orientation="vertical",
                            font_size=float(pitch) * 0.8,
                            region_index=len(regions),
                            column_index=k,
                            line_index=b_idx,
                            reading_order=order,
                        )
                        order += 1
                        segs.append(seg)
                        all_segments.append(seg)
                    band_columns.append(
                        Column(
                            index=k,
                            bbox=_bbox_of([s.bbox for s in segs]),
                            orientation="vertical",
                            segments=segs,
                        )
                    )
                if band_columns:
                    regions.append(
                        Region(
                            index=len(regions),
                            bbox=_bbox_of([c.bbox for c in band_columns]),
                            columns=band_columns,
                        )
                    )
            zone_meta.append({"y0": y0, "y1": y1, "orientation": "vertical",
                              "pitch": pitch, "offset": offset, "strength": round(strength, 2),
                              "bands": len(bands)})
        else:
            rows = _horizontal_rows(image, y0, y1)
            for k, row in enumerate(rows):
                segs = []
                for b_idx, b in enumerate(row):
                    seg = Segment(
                        id=f"z{z_idx:02d}c{k:03d}b{b_idx:02d}",
                        bbox=b,
                        orientation="horizontal",
                        font_size=estimate_font_size(image, b),
                        region_index=z_idx,
                        column_index=k,
                        line_index=b_idx,
                        reading_order=order,
                    )
                    order += 1
                    segs.append(seg)
                    all_segments.append(seg)
                columns.append(Column(index=k, bbox=_bbox_of(row), orientation="horizontal", segments=segs))
            zone_meta.append({"y0": y0, "y1": y1, "orientation": "horizontal", "rows": len(rows)})

        if columns:
            regions.append(Region(index=len(regions), bbox=_bbox_of([c.bbox for c in columns]), columns=columns))

    for idx, region in enumerate(regions):
        region.index = idx
        for col in region.columns:
            for seg in col.segments:
                seg.region_index = idx

    return {
        "regions": [r.to_dict() for r in regions],
        "segments": [s.to_dict() for s in all_segments],
        "regions_tree": {},
        "runs": [],
        "zones": zone_meta,
        "median_font": float(np.median([s.font_size for s in all_segments])) if all_segments else 0,
        "char_size": float(np.median([s.font_size for s in all_segments])) if all_segments else 0,
    }


def build_layout(
    image: np.ndarray,
    boxes: Optional[Sequence[Box]] = None,
    *,
    direction: str = "vertical-rtl",
    gap_factor: float = 0.45,
    min_gap: int = 10,
) -> Dict:
    """检测 + 全局列聚类 + 列流分组 + 排序，返回可序列化版面树。

    不用递归 XY-cut：报纸的检测框是长竖条，会跨越分区空白，
    导致 XY-cut 无法切分。先按 x 聚列，再按 y 重叠把相邻列连成文章流。
    """
    if boxes is None:
        boxes = detect_boxes(image)
    if not boxes:
        return {"regions": [], "segments": [], "regions_tree": {}, "median_font": 0}

    filtered: List[Box] = []
    for b in boxes:
        if box_area(b) < 60:
            continue
        if box_ink_ratio(image, b) < 0.01:
            continue
        filtered.append(b)
    boxes = filtered or list(boxes)

    separators = detect_separators(image)
    boxes = split_boxes_by_separators(boxes, separators)

    fonts = [estimate_font_size(image, b) for b in boxes]
    median_font = float(np.median(fonts)) if fonts else 0.0

    vertical = [b for b in boxes if (b[3] - b[1]) >= (b[2] - b[0]) * 1.3]
    horizontal = [b for b in boxes if b not in vertical]

    widths = [b[2] - b[0] for b in vertical] or [(b[2] - b[0]) for b in boxes]
    col_width = float(np.median(widths)) if widths else 20.0
    char_size = max(8.0, col_width)

    # ---- 竖排：全局聚列 ------------------------------------------------ #
    col_groups: List[List[Box]] = []
    if vertical:
        col_groups = _cluster_columns_by_center(vertical, col_width)
    col_groups = [sorted(g, key=lambda b: b[1]) for g in col_groups]

    # 同一竖列里上下可能叠着不同文章：先按 y 大间隙切成 run
    runs: List[Dict] = []
    h_lines = separators.get("h", [])
    for group in col_groups:
        gx0, _, gx1, _ = _bbox_of(group)
        cut_ys = [
            y
            for (y, lx0, lx1) in h_lines
            if min(lx1, gx1) - max(lx0, gx0) > (gx1 - gx0) * 0.25
        ]
        for run_boxes in _split_runs(group, max_gap=max(14.0, col_width * 1.1), cut_ys=cut_ys):
            bb = _bbox_of(run_boxes)
            runs.append(
                {
                    "boxes": run_boxes,
                    "bbox": bb,
                    "x0": bb[0],
                    "x1": bb[2],
                    "y0": bb[1],
                    "y1": bb[3],
                }
            )

    # ---- 文章行分带：以横贯版面的分隔线为硬边界 ----------------------- #
    # 报纸的分隔线（版框、横隔线）就是天然的"文章行"边界。
    # 比"按检测框 y 重叠聚类"可靠：长栏会跨行，聚类会整页串成一带。
    H, W = image.shape[:2]
    boundary_ys = sorted(
        {
            int(y)
            for (y, lx0, lx1) in h_lines
            if (lx1 - lx0) > W * 0.18 and H * 0.01 < y < H * 0.99
        }
    )
    edges = [0] + boundary_ys + [H]
    # 过窄的带（线误检/双线）与相邻带合并
    merged_edges = [edges[0]]
    for y in edges[1:]:
        if y - merged_edges[-1] >= max(24, col_width * 0.8):
            merged_edges.append(y)
    bands_by_id: Dict[int, List[Dict]] = {}
    for run in runs:
        cy = (run["y0"] + run["y1"]) / 2.0
        band_id = 0
        for i in range(len(merged_edges) - 1):
            if merged_edges[i] <= cy < merged_edges[i + 1]:
                band_id = i
                break
        bands_by_id.setdefault(band_id, []).append(run)
    bands = [bands_by_id[k] for k in sorted(bands_by_id)]

    # ---- 横排：按 y 聚成行，再把相邻行并成块 ------------------------- #
    h_blocks: List[List[Box]] = []
    if horizontal:
        rows = _cluster_rows_by_center(horizontal, col_width)
        # 民国横排文字多为右起左行（報頭、廣告標題），按 x 降序排列
        rows = [sorted(r, key=lambda b: -(b[0] + b[2])) for r in rows]
        rows.sort(key=lambda r: _bbox_of(r)[1])
        h_blocks = _merge_rows_into_blocks(rows, col_width)

    # ---- 汇总 region 并排序 -------------------------------------------- #
    region_specs: List[Dict] = []
    for block in h_blocks:
        region_specs.append(
            {
                "kind": "text",
                "columns": [{"boxes": block, "bbox": _bbox_of(block)}],
                "horizontal": True,
            }
        )
    for band in bands:
        columns_of_runs: List[List[Dict]] = []
        for run in sorted(band, key=lambda r: -r["x1"]):
            placed = False
            for col_runs in columns_of_runs:
                ref = col_runs[0]
                overlap = min(run["x1"], ref["x1"]) - max(run["x0"], ref["x0"])
                span = min(run["x1"] - run["x0"], ref["x1"] - ref["x0"])
                if span > 0 and overlap >= span * 0.5:
                    col_runs.append(run)
                    placed = True
                    break
            if not placed:
                columns_of_runs.append([run])
        columns_of_runs.sort(key=lambda rs: -max(r["x1"] for r in rs))
        cols = []
        for col_runs in columns_of_runs:
            col_runs.sort(key=lambda r: r["y0"])
            boxes = [b for run in col_runs for b in run["boxes"]]
            cols.append({"boxes": boxes, "bbox": _bbox_of(boxes)})
        region_specs.append({"kind": "text", "columns": cols, "horizontal": False})

    # 阅读顺序：上 -> 下；同一水平带内 右 -> 左
    def spec_bbox(spec: Dict) -> Box:
        return _bbox_of([c["bbox"] for c in spec["columns"]])

    region_specs.sort(key=lambda spec: (spec_bbox(spec)[1], -spec_bbox(spec)[2]))

    regions: List[Region] = []
    all_segments: List[Segment] = []
    order = 0
    for r_idx, spec in enumerate(region_specs):
        columns: List[Column] = []
        region_boxes: List[Box] = []
        for c_idx, crect in enumerate(spec["columns"]):
            group = crect["boxes"]
            orientation = "horizontal" if spec["horizontal"] else "vertical"
            col = Column(index=c_idx, bbox=_bbox_of(group), orientation=orientation)
            for s_idx, b in enumerate(group):
                fs = estimate_font_size(image, b)
                seg = Segment(
                    id=f"r{r_idx:02d}c{c_idx:02d}s{s_idx:02d}",
                    bbox=b,
                    orientation=orientation,
                    font_size=fs,
                    region_index=r_idx,
                    column_index=c_idx,
                    line_index=s_idx,
                    reading_order=order,
                )
                order += 1
                col.segments.append(seg)
                all_segments.append(seg)
                region_boxes.append(b)
            columns.append(col)
        regions.append(
            Region(index=r_idx, bbox=_bbox_of(region_boxes), columns=columns)
        )

    return {
        "regions": [r.to_dict() for r in regions],
        "segments": [s.to_dict() for s in all_segments],
        "regions_tree": {},
        "runs": [
            {"bbox": r["bbox"], "x0": r["x0"], "x1": r["x1"], "y0": r["y0"], "y1": r["y1"]}
            for r in runs
        ],
        "median_font": median_font,
        "char_size": char_size,
    }


def detect_separators(image: np.ndarray) -> Dict[str, List[Tuple[int, int, int]]]:
    """检测报纸的框线与分隔线。

    返回 {"h": [(y, x0, x1), ...], "v": [(x, y0, y1), ...]}。
    只保留足够长的线，避免把字笔画当成线。
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = ink.shape
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, w // 40), 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, h // 40)))
    h_lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, h_kernel, iterations=1)
    v_lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, v_kernel, iterations=1)

    h_out: List[Tuple[int, int, int]] = []
    count, _, stats, _ = cv2.connectedComponentsWithStats(h_lines, 8)
    for i in range(1, count):
        x, y, ww, hh, area = stats[i]
        if ww < w * 0.05 and ww < 60:
            continue
        h_out.append((int(y + hh // 2), int(x), int(x + ww)))
    v_out: List[Tuple[int, int, int]] = []
    count, _, stats, _ = cv2.connectedComponentsWithStats(v_lines, 8)
    for i in range(1, count):
        x, y, ww, hh, area = stats[i]
        if hh < h * 0.03 and hh < 50:
            continue
        v_out.append((int(x + ww // 2), int(y), int(y + hh)))
    return {"h": h_out, "v": v_out}


def split_boxes_by_separators(
    boxes: Sequence[Box], separators: Dict[str, List[Tuple[int, int, int]]]
) -> List[Box]:
    """用框线把跨线的检测框切开。

    OCR 检测框经常跨过栏框/横隔线，导致一篇文章的尾巴和下一篇的开头连成一条。
    切开后每段只属于一个版面单元。
    """
    hs = separators.get("h", [])
    vs = separators.get("v", [])
    out: List[Box] = []
    for b in boxes:
        x0, y0, x1, y1 = b
        # 横线切 y
        cuts = [
            y
            for (y, lx0, lx1) in hs
            if y0 + 3 < y < y1 - 3 and (min(x1, lx1) - max(x0, lx0)) > (x1 - x0) * 0.3
        ]
        y_parts = [y0] + sorted(set(cuts)) + [y1]
        # 竖线切 x
        vcuts = [
            x
            for (x, ly0, ly1) in vs
            if x0 + 3 < x < x1 - 3 and (min(y1, ly1) - max(y0, ly0)) > (y1 - y0) * 0.3
        ]
        x_parts = [x0] + sorted(set(vcuts)) + [x1]
        for ya, yb in zip(y_parts, y_parts[1:]):
            for xa, xb in zip(x_parts, x_parts[1:]):
                if xb - xa >= 6 and yb - ya >= 6:
                    out.append((int(xa), int(ya), int(xb), int(yb)))
    return out
def _split_runs(
    boxes: Sequence[Box], max_gap: float, cut_ys: Optional[Sequence[int]] = None
) -> List[List[Box]]:
    """把同一竖列中按 y 排序的检测框切成连续段。

    y 方向出现明显空白（超过 max_gap）说明上下是不同文章/版块；
    横贯该栏的框线（cut_ys）即使没有空白也要切断。
    """
    ordered = sorted(boxes, key=lambda b: b[1])
    runs: List[List[Box]] = []
    current: List[Box] = []
    last_bottom = None
    cuts = sorted(cut_ys or [])
    for b in ordered:
        crossed = False
        if current and last_bottom is not None:
            crossed = any(last_bottom <= y <= b[1] + 2 for y in cuts)
        if current and last_bottom is not None and (b[1] - last_bottom > max_gap or crossed):
            runs.append(current)
            current = []
        current.append(b)
        last_bottom = max(last_bottom or b[3], b[3])
    if current:
        runs.append(current)
    return runs


def _merge_rows_into_blocks(rows: List[List[Box]], col_width: float) -> List[List[Box]]:
    blocks: List[List[Box]] = []
    for row in rows:
        rb = _bbox_of(row)
        placed = False
        for block in blocks:
            bb = _bbox_of(block)
            y_gap = rb[1] - bb[3]
            x_overlap = min(rb[2], bb[2]) - max(rb[0], bb[0])
            if y_gap <= col_width * 1.2 and x_overlap > 0:
                block.extend(row)
                placed = True
                break
        if not placed:
            blocks.append(list(row))
    blocks.sort(key=lambda b: _bbox_of(b)[1])
    return blocks


# --------------------------------------------------------------------------- #
# 可视化
# --------------------------------------------------------------------------- #


def render_layout(image: np.ndarray, layout: Dict, path: str) -> str:
    vis = image.copy()
    palette = _palette(len(layout.get("regions", [])))
    for region in layout.get("regions", []):
        color = palette[int(region["index"]) % len(palette)]
        x0, y0, x1, y1 = region["bbox"]
        cv2.rectangle(vis, (x0, y0), (x1, y1), color, 3)
        cv2.putText(
            vis,
            f'R{region["index"]}',
            (x0 + 4, max(y0 + 26, 22)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
            cv2.LINE_AA,
        )
        for col in region.get("columns", []):
            cx0, cy0, cx1, cy1 = col["bbox"]
            cv2.rectangle(vis, (cx0, cy0), (cx1, cy1), color, 1)
            for seg in col.get("segments", []):
                sx0, sy0, sx1, sy1 = seg["bbox"]
                cv2.rectangle(vis, (sx0, sy0), (sx1, sy1), (0, 0, 255), 1)
    cv2.imwrite(path, vis)
    return path


def _palette(n: int) -> List[Tuple[int, int, int]]:
    rng = np.random.default_rng(20261203)
    colors = []
    for _ in range(max(1, n)):
        colors.append(tuple(int(v) for v in rng.integers(30, 220, 3)))
    return colors


def layout_fingerprint(layout: Dict) -> str:
    payload = json.dumps(
        [(s["id"], s["bbox"]) for s in layout.get("segments", [])],
        ensure_ascii=False,
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]

"""确定性栏目绑定：聚合前用版面几何锁定标题-正文单元。

优先级：空间紧邻为主，article_id 仅作弱参考/兜底。
正文由绑定单元按阅读顺序确定性拼接；LLM 不做跨组归并，也不生成正文。
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Set, Tuple


# 单独成组、不硬绑到新闻标题的标签
STANDALONE_LABELS = frozenset(
    {
        "masthead",
        "advertisement",
        "caption",
        "metadata",
        "ignore",
        "notice",
        "announcement",
    }
)

# 正文类：可绑到标题
BODY_LABELS = frozenset({"body", "text", "content"})

# 标题类
TITLE_LABELS = frozenset({"title"})
SUBTITLE_LABELS = frozenset({"subtitle"})

# 归一化坐标邻接容差（刻意收紧，避免宽框/跨栏误绑）
X_GAP_TOL = 0.04
Y_GAP_TOL = 0.04
# 同栏判定：中心 x 距离小于此值视为同一竖栏
SAME_COLUMN_X = 0.045
# 竖排：标题中心与正文中心的最大水平距（约一栏半）
MAX_TITLE_BODY_CX_GAP = 0.11
# 空间绑定时拒绝过宽的「整片」正文框（多半是误划的跨栏大框）
MAX_SPATIAL_BODY_WIDTH = 0.14
# 左邻栏水平中心距下限（正文须在标题左侧）
MIN_LEFT_CX_GAP = 0.005
# y 重叠率阈值（相对较短边）
MIN_Y_OVERLAP_RATIO = 0.5
# 标题相对正文过窄时，改用标题 y 中心落点判定
TITLE_NARROW_RATIO = 0.55

# 极短碎片：禁止独立成篇
FRAGMENT_MAX_CHARS = 2
# 期号/报头残片模式
_META_FRAGMENT_RE = re.compile(
    r"^[\(（]?[一二三四五六七八九十百零〇两兩\d]+[\)）]?[\s期星號号刊页頁日年月日]*$",
)
_AD_PRICE_RE = re.compile(r"[價价元角分冊册售每幅廣告广告精裝精装]")


def _as_bbox(region: Dict) -> Optional[Tuple[float, float, float, float]]:
    bbox = region.get("bbox")
    if not isinstance(bbox, dict):
        return None
    try:
        x = float(bbox.get("x", 0))
        y = float(bbox.get("y", 0))
        w = float(bbox.get("width", 0))
        h = float(bbox.get("height", 0))
    except (TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None
    return x, y, x + w, y + h


def _interval_overlap_len(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _interval_overlap_ratio(a0: float, a1: float, b0: float, b1: float) -> float:
    """重叠长度 / min(两段长度)。"""
    overlap = _interval_overlap_len(a0, a1, b0, b1)
    if overlap <= 0:
        return 0.0
    short = min(a1 - a0, b1 - b0)
    if short <= 1e-9:
        return 0.0
    return overlap / short


def _center(box: Tuple[float, float, float, float]) -> Tuple[float, float]:
    x0, y0, x1, y1 = box
    return (x0 + x1) / 2.0, (y0 + y1) / 2.0


def _region_text(region: Dict) -> str:
    return str(
        region.get("raw_text")
        or region.get("final_region_text")
        or region.get("text")
        or ""
    ).strip()


def _norm_title_key(text: str) -> str:
    """标题去重键：去空白与常见标点。"""
    s = re.sub(r"[\s\u3000　]+", "", text or "")
    s = re.sub(r"[【】\[\]（）\(\)：:、，,。\.！!？?·・\-—_]+", "", s)
    return s


def _cjk_len(text: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fff]", text or ""))


def _label(region: Dict) -> str:
    return str(region.get("label") or "").strip().lower()


def _article_id(region: Dict) -> str:
    return str(region.get("article_id") or "").strip()


def _region_id(region: Dict) -> str:
    return str(region.get("region_id") or region.get("id") or "")


def _is_fragment_text(text: str, *, as_title: bool = False) -> bool:
    """极短残片判定。

    标题允许 2 字新闻题（如「時評」「社論」）；仅 1 字或期号残片才降级。
    非标题（广告/元数据/正文）则 1~2 字也视为碎片。
    """
    t = re.sub(r"\s+", "", text or "")
    if not t:
        return True
    if _META_FRAGMENT_RE.match(t) and len(t) <= 12:
        return True
    cjk = _cjk_len(t)
    if as_title:
        return cjk <= 1 and len(t) <= 2
    return cjk <= FRAGMENT_MAX_CHARS and len(t) <= FRAGMENT_MAX_CHARS + 2


def _looks_like_ad_text(text: str) -> bool:
    t = text or ""
    if not t:
        return True
    if _AD_PRICE_RE.search(t):
        return True
    # 书目价目常见短行堆叠
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    if len(lines) >= 4 and sum(1 for ln in lines if len(ln) <= 8) >= max(3, len(lines) // 2):
        return True
    return False


def _is_soft_body_candidate(region: Dict) -> bool:
    """被误标为 advertisement 的长新闻正文，可作为空间绑定候选。"""
    if _label(region) not in {"advertisement", "ignore", "other", ""}:
        return False
    text = _region_text(region)
    if len(text) < 40:
        return False
    if _looks_like_ad_text(text):
        return False
    return True


def _reading_sort_key(region: Dict, direction: str) -> Tuple:
    """栏间右→左、栏内上→下（竖排）；横排则上→下、左→右。"""
    box = _as_bbox(region)
    order = int(region.get("order") or 0)
    if box is None:
        return (0.0, 0.0, order)
    cx, cy = _center(box)
    if str(direction or "").startswith("horizontal"):
        return (round(cy, 2), round(cx, 3), order)
    col_bucket = -round(cx / SAME_COLUMN_X)
    return (col_bucket, round(cy, 3), order)


def _sort_regions(regions: Sequence[Dict], direction: str) -> List[Dict]:
    return sorted(regions, key=lambda r: _reading_sort_key(r, direction))


def _unit_reading_key(unit: Dict, direction: str) -> Tuple:
    """单元阅读序：报头/元数据优先，其余取标题或首块位置。"""
    kind = str(unit.get("kind") or "")
    kind_rank = 0 if kind in {"masthead", "metadata"} else 1
    regions = []
    if unit.get("title_region"):
        regions.append(unit["title_region"])
    regions.extend(unit.get("body_regions") or [])
    regions.extend(unit.get("regions") or [])
    if not regions:
        return (kind_rank, 0.0, 0.0, 0)
    first = _sort_regions(regions, direction)[0]
    pos = _reading_sort_key(first, direction)
    return (kind_rank, *pos)


def _y_band_compatible(
    tbox: Tuple[float, float, float, float],
    bbox: Tuple[float, float, float, float],
) -> bool:
    """标题与正文是否处于同一水平带。"""
    tx0, ty0, tx1, ty1 = tbox
    bx0, by0, bx1, by1 = bbox
    title_w = tx1 - tx0
    title_h = ty1 - ty0
    body_w = bx1 - bx0
    body_h = by1 - by0
    overlap_ratio = _interval_overlap_ratio(ty0, ty1, by0, by1)
    if overlap_ratio >= MIN_Y_OVERLAP_RATIO:
        return True
    # 标题远窄于正文：用标题 y 中心是否落在正文 y 范围内（含小容差）
    if title_w < body_w * TITLE_NARROW_RATIO or title_h < body_h * 0.45:
        _, tcy = _center(tbox)
        if (by0 - Y_GAP_TOL) <= tcy <= (by1 + Y_GAP_TOL):
            return True
    # 几乎相接的水平带（容差内）
    if overlap_ratio <= 0 and _interval_overlap_len(
        ty0 - Y_GAP_TOL, ty1 + Y_GAP_TOL, by0, by1
    ) > 0:
        # 仍要求中心落点或较短边重叠率不太差
        _, tcy = _center(tbox)
        if (by0 - Y_GAP_TOL) <= tcy <= (by1 + Y_GAP_TOL):
            return True
    return False


# 标题关键词 → 正文应出现的线索（空间分接近时作弱亲和度）
_CONTENT_HINTS: Tuple[Tuple[Tuple[str, ...], Tuple[str, ...]], ...] = (
    (
        ("請命", "请命", "兒童", "孩童", "災童", "灾童", "童子軍", "童子军", "童軍", "童军"),
        (
            "無家可歸",
            "无家可归",
            "災難",
            "灾难",
            "逃難",
            "逃难",
            "痛苦",
            "兒童",
            "孩童",
            "青年會",
            "青年会",
            "喪",
            "丧",
            "教育班",
            "童軍",
            "童军",
            "同胞",
            "維持",
            "维持",
            "開設",
            "开设",
        ),
    ),
    (
        ("北平", "新組織", "新组织"),
        ("臨時", "临时", "南京", "條約", "条约", "王克敏", "政府", "新政", "失守", "湯爾和", "汤尔和"),
    ),
    (
        ("申報", "申报", "申邦", "由報", "停刊", "停版", "停刑", "專刊"),
        ("停刊", "停版", "停刑", "大公報", "大公报", "上海版", "報稿", "老報", "夕刊", "通告"),
    ),
    (
        ("徽州", "四通"),
        ("公路", "屯溪", "歙", "休寧", "休宁", "婺源", "交通", "杭徽"),
    ),
    (
        ("金華", "金华", "金華宴", "金华宴"),
        ("金華", "金华", "浙贛", "浙赣", "杭州", "安靜", "安静", "交通"),
    ),
    (
        ("返鄉", "返乡", "運動會", "运动会", "墾殖", "垦殖"),
        (
            "返鄉",
            "返乡",
            "給假",
            "给假",
            "回家",
            "人員",
            "人员",
            "乘",
            "路車",
            "路车",
            "開路",
            "开路",
            "杭州",
            "金華",
            "金华",
            "籌備",
            "筹备",
        ),
    ),
    (
        ("旅館", "旅馆"),
        ("旅館", "旅馆", "房金", "行李", "客", "設備", "设备", "旅"),
    ),
    (
        ("六輪", "九班", "本周", "本週"),
        ("班", "輪", "轮", "車", "车", "週", "周"),
    ),
)


def _strip_leading_title_echoes(
    body_text: str, title_texts: Sequence[str]
) -> str:
    """去掉正文开头被 OCR 吸进去的标题回声，避免亲和度误判。"""
    text = str(body_text or "")
    if not text:
        return text
    # 多轮：长短标题都可能粘在段首
    for _ in range(3):
        stripped = False
        for title in sorted(
            (str(t or "").strip() for t in title_texts),
            key=len,
            reverse=True,
        ):
            if len(title) < 2:
                continue
            if text.startswith(title):
                text = text[len(title) :].lstrip(" ：:，,。．、")
                stripped = True
                break
            nt = _norm_title_key(title)
            nb = _norm_title_key(text)
            if nt and nb.startswith(nt) and len(nt) >= 2:
                # 按原文字符推进到归一化前缀之后
                kept = []
                norm_pos = 0
                for ch in text:
                    if norm_pos < len(nt) and _norm_title_key(ch):
                        if _norm_title_key(ch) == nt[norm_pos]:
                            norm_pos += 1
                            continue
                        break
                    if norm_pos >= len(nt):
                        kept.append(ch)
                    elif not _norm_title_key(ch):
                        # 标题内空白/标点，跳过
                        continue
                    else:
                        break
                if norm_pos >= len(nt):
                    text = "".join(kept).lstrip(" ：:，,。．、")
                    stripped = True
                    break
        if not stripped:
            break
    return text


def _content_affinity_delta(
    title: Dict,
    body: Dict,
    *,
    page_titles: Optional[Sequence[str]] = None,
    body_text_override: Optional[str] = None,
) -> float:
    """弱内容亲和：匹配则降分（更好），明显错配则加分。"""
    title_text = _region_text(title)
    raw_body = (
        body_text_override
        if body_text_override is not None
        else _region_text(body)
    )
    titles_for_strip = list(page_titles or [])
    if title_text and title_text not in titles_for_strip:
        titles_for_strip.append(title_text)
    body_text = _strip_leading_title_echoes(raw_body, titles_for_strip)
    delta = 0.0

    matched: Optional[Tuple[Tuple[str, ...], Tuple[str, ...]]] = None
    for title_keys, body_keys in _CONTENT_HINTS:
        if any(k in title_text for k in title_keys):
            matched = (title_keys, body_keys)
            break

    # 正文粘了「其他篇」的标题标记才罚；本篇 body_keys 里的共享词（金華/杭州）不罚
    own_body_keys = set(matched[1]) if matched else set()
    for title_keys, _body_keys in _CONTENT_HINTS:
        if matched and title_keys == matched[0]:
            continue
        markers = [
            k
            for k in title_keys
            if len(k) >= 2 and k not in own_body_keys
        ]
        if any(k in body_text for k in markers) and not any(
            k in title_text for k in title_keys
        ):
            delta += 0.06
            break

    if matched:
        title_keys, body_keys = matched
        hits = sum(1 for k in body_keys if k in body_text) + sum(
            1 for k in title_keys if k in body_text
        )
        if hits:
            delta -= 0.04 + 0.02 * min(3, hits - 1)
        else:
            for other_t, other_b in _CONTENT_HINTS:
                if other_t == title_keys:
                    continue
                if any(k in body_text for k in other_b) and not any(
                    k in body_text for k in body_keys
                ):
                    delta += 0.05
                    break
    else:
        nb = _norm_title_key(body_text)
        nt = _norm_title_key(title_text)
        if nb and nt and (nb == nt or nb in nt or nt in nb) and len(nb) <= 12:
            delta += 0.08
    return delta


def _text_quality_penalty(title: Dict, body: Dict) -> float:
    """短正文/标题回声降权，避免 7 字回声抢走邻题。"""
    body_text = _region_text(body)
    title_text = _region_text(title)
    score = 0.0
    if len(body_text) < 20:
        score += 0.04
    nb = _norm_title_key(body_text)
    nt = _norm_title_key(title_text)
    if nb and nt and (nb == nt or nb in nt or nt in nb):
        score += 0.12
    score += _content_affinity_delta(title, body)
    return score


def _looks_like_title_text(text: str) -> bool:
    """误标为 body 的短标题（如「小旅館」）。过长易把短正文误升为题。"""
    t = re.sub(r"[\s\u3000　]+", "", text or "")
    if not t or len(t) < 2 or len(t) > 8:
        return False
    if _cjk_len(t) < max(2, int(len(t) * 0.8)):
        return False
    if re.search(r"[。！？?!；;，,、：:]", text or ""):
        return False
    # 测试/泛化短句、正文口吻，禁止升为标题
    if re.search(
        r"(文字|正文|內容|内容|消息|報導|报道|聲明|声明|本報|本报)",
        t,
    ):
        return False
    # 含谓语/处所等，更像短句正文
    if re.search(r"[是在有於于將将已之為为]$", t):
        return False
    if re.search(r"(處|处|昨|已|將|将|設|设|報於|报于)", t):
        return False
    return True


def _promote_mislabeled_titles(regions: Sequence[Dict]) -> List[Dict]:
    """把明显是标题的短 body 提升为 title。"""
    out: List[Dict] = []
    for region in regions:
        if _label(region) in BODY_LABELS and _looks_like_title_text(
            _region_text(region)
        ):
            promoted = dict(region)
            promoted["label"] = "title"
            promoted["_promoted_from_body"] = True
            out.append(promoted)
        else:
            out.append(region)
    return out


_MIXED_TOPIC_LEFT = ("停刊", "停版", "通告", "夕刊", "報稿", "报稿")
_MIXED_TOPIC_RIGHT = (
    "給假",
    "给假",
    "回家",
    "開路",
    "开路",
    "請處",
    "请处",
    "兵員",
    "兵员",
    "乘車",
    "乘车",
    "路車",
    "路车",
)


def _split_mixed_topic_paragraph(text: str) -> List[str]:
    """停刊通告与返乡人员挤在同一 OCR 段时，按主题标记切开。"""
    if len(text) < 40:
        return [text]
    has_left = any(m in text for m in _MIXED_TOPIC_LEFT)
    has_right = any(m in text for m in _MIXED_TOPIC_RIGHT)
    if not (has_left and has_right):
        return [text]
    # 取最靠前的返乡类标记，尽量把「請處兵員…開路」一并划到返乡段
    candidates: List[int] = []
    for marker in _MIXED_TOPIC_RIGHT:
        idx = text.find(marker)
        if idx > 8:
            candidates.append(idx)
    if not candidates:
        return [text]
    idx = min(candidates)
    cut = idx
    for j in range(idx - 1, max(0, idx - 24), -1):
        if text[j] in "，,、；;。":
            cut = j + 1
            break
    if cut <= 0:
        return [text]
    left, right = text[:cut].strip(), text[cut:].strip()
    if left and right and len(left) >= 8 and len(right) >= 8:
        return [left, right]
    return [text]


def _split_body_paragraphs(text: str) -> List[str]:
    raw = str(text or "").strip()
    if not raw:
        return []
    parts = [p.strip() for p in re.split(r"\n+", raw) if p.strip()]
    if not parts:
        parts = [raw]
    refined: List[str] = []
    for part in parts:
        # 长句按句号切开，便于停刊/返乡等混栏重绑
        if len(part) >= 48 and re.search(r"[。！？]", part):
            chunks = [
                s.strip()
                for s in re.split(r"(?<=[。！？])", part)
                if s.strip()
            ]
            seeds = chunks or [part]
        else:
            seeds = [part]
        for seed in seeds:
            refined.extend(_split_mixed_topic_paragraph(seed))
    return refined


def _virtual_body_region(source: Dict, text: str, suffix: str) -> Dict:
    """同一 bbox 上的段落切片，便于按内容重绑且不丢 OCR 原文。"""
    virtual = dict(source)
    base_id = _region_id(source) or "body"
    virtual["region_id"] = f"{base_id}::{suffix}"
    virtual["raw_text"] = text
    virtual["final_region_text"] = text
    virtual["text"] = text
    virtual["_virtual_paragraph"] = True
    virtual["_source_region_id"] = base_id
    return virtual


def _strip_title_prefix_from_body(title_text: str, body_text: str) -> str:
    """正文若以本篇标题开头，去掉回声（仍是 OCR 子集）。"""
    if not title_text or not body_text:
        return body_text
    return _strip_leading_title_echoes(body_text, [title_text])


def _spatial_body_score(
    title: Dict, body: Dict, direction: str
) -> Optional[float]:
    """标题-正文空间邻接得分；越小越好。不邻接返回 None。"""
    tbox = _as_bbox(title)
    bbox = _as_bbox(body)
    if tbox is None or bbox is None:
        return None
    tx0, ty0, tx1, ty1 = tbox
    bx0, by0, bx1, by1 = bbox
    tcx, tcy = _center(tbox)
    bcx, bcy = _center(bbox)
    body_w = bx1 - bx0
    body_h = by1 - by0

    # 拒绝跨栏大框的空间绑定（article_id 路径不受此限）
    if body_w > MAX_SPATIAL_BODY_WIDTH and body_w > body_h * 0.55:
        return None

    if str(direction or "").startswith("horizontal"):
        # 横排：正文在标题下方，x 重叠率足够
        if bcy < tcy - 0.02:
            return None
        x_ratio = _interval_overlap_ratio(tx0, tx1, bx0, bx1)
        if x_ratio < MIN_Y_OVERLAP_RATIO:
            # 窄标题：中心落在正文 x 范围
            if not ((bx0 - X_GAP_TOL) <= tcx <= (bx1 + X_GAP_TOL)):
                return None
        gap_y = max(0.0, by0 - ty1)
        if gap_y > Y_GAP_TOL * 2.5:
            return None
        if abs(bcx - tcx) > MAX_TITLE_BODY_CX_GAP:
            return None
        return gap_y + abs(bcx - tcx) * 0.5 + _text_quality_penalty(title, body)

    # 竖排：正文在标题正左方紧邻，或正下方同栏
    if not _y_band_compatible(tbox, bbox):
        # 下方同栏可放宽 y 带：要求 x 重叠且正文在下
        x_ratio = _interval_overlap_ratio(tx0, tx1, bx0, bx1)
        below_ok = (
            bcy > tcy
            and (x_ratio >= MIN_Y_OVERLAP_RATIO or abs(bcx - tcx) <= SAME_COLUMN_X)
            and by0 >= ty0 - Y_GAP_TOL
        )
        if not below_ok:
            return None
        edge_gap = max(0.0, by0 - ty1)
        if edge_gap > Y_GAP_TOL * 3:
            return None
        return 0.05 + edge_gap + abs(bcx - tcx) * 0.5 + _text_quality_penalty(
            title, body
        )

    cx_gap = tcx - bcx  # >0 表示正文中心在标题左侧
    edge_gap = max(0.0, tx0 - bx1)

    # 正左方：正文中心在左，且正文右缘不超过标题左缘太多（禁止右侧重叠栏）
    left_neighbor = (
        MIN_LEFT_CX_GAP <= cx_gap <= MAX_TITLE_BODY_CX_GAP
        and bx1 <= tx0 + X_GAP_TOL
        and edge_gap <= X_GAP_TOL * 2.5
    )
    left_near = (
        MIN_LEFT_CX_GAP <= cx_gap <= MAX_TITLE_BODY_CX_GAP
        and bx1 <= tx0 + X_GAP_TOL * 1.5
        and edge_gap <= MAX_TITLE_BODY_CX_GAP
    )
    # 正下方同栏：正文须真正在标题下方，而非右侧重叠栏的中心略低
    same_col_below = (
        by0 >= ty1 - Y_GAP_TOL
        and abs(bcx - tcx) <= SAME_COLUMN_X
        and _interval_overlap_ratio(tx0, tx1, bx0, bx1) >= 0.35
    )

    if not (left_neighbor or left_near or same_col_below):
        return None

    v_pen = abs(bcy - tcy) * 0.25
    if left_neighbor or left_near:
        score = cx_gap + edge_gap * 0.35 + v_pen
    else:
        score = 0.04 + max(0.0, by0 - ty1) + abs(bcx - tcx) * 0.5
    return score + _text_quality_penalty(title, body)


def _collect_body_candidates(regions: Sequence[Dict]) -> List[Dict]:
    bodies = [r for r in regions if _label(r) in BODY_LABELS]
    soft = [r for r in regions if _is_soft_body_candidate(r)]
    # soft 候选追加；保留原 label 供后续 kind 判断，但参与空间匹配
    return bodies + soft


def _pick_continuation_bodies(
    title: Dict,
    primary: Dict,
    candidates: Sequence[Dict],
    direction: str,
    *,
    max_bodies: int = 4,
) -> List[Dict]:
    """在已选定主正文后，向左（竖排）续栏。"""
    chosen = [primary]
    remaining = [b for b in candidates if _region_id(b) != _region_id(primary)]
    while len(chosen) < max_bodies:
        prev = chosen[-1]
        prev_box = _as_bbox(prev)
        if prev_box is None:
            break
        pcx, _ = _center(prev_box)
        best: Optional[Tuple[float, Dict]] = None
        for body in remaining:
            score = _spatial_body_score(title, body, direction)
            if score is None:
                # 相对上一栏的左邻也可
                box = _as_bbox(body)
                if box is None or prev_box is None:
                    continue
                if not _y_band_compatible(prev_box, box):
                    continue
                bcx, _ = _center(box)
                step = pcx - bcx
                edge = max(0.0, prev_box[0] - box[2])
                if not (MIN_LEFT_CX_GAP <= step <= MAX_TITLE_BODY_CX_GAP):
                    continue
                if edge > X_GAP_TOL * 2.5:
                    continue
                score = step + edge * 0.35
            box = _as_bbox(body)
            if box is None:
                continue
            bcx, _ = _center(box)
            step = pcx - bcx
            if not (MIN_LEFT_CX_GAP <= step <= MAX_TITLE_BODY_CX_GAP):
                continue
            if best is None or score < best[0]:
                best = (score, body)
        if best is None:
            break
        chosen.append(best[1])
        remaining = [b for b in remaining if _region_id(b) != _region_id(best[1])]
    return chosen


def _compact_unit(
    *,
    unit_id: str,
    kind: str,
    bound: bool,
    title_region: Optional[Dict],
    subtitle_regions: Sequence[Dict],
    body_regions: Sequence[Dict],
    extra_regions: Sequence[Dict],
    direction: str,
    bind_method: str,
) -> Dict:
    title_region = dict(title_region) if title_region else None
    subtitle_regions = _sort_regions(list(subtitle_regions), direction)
    body_regions = _sort_regions(list(body_regions), direction)
    extra_regions = _sort_regions(list(extra_regions), direction)

    all_regions: List[Dict] = []
    if title_region:
        all_regions.append(title_region)
    all_regions.extend(subtitle_regions)
    all_regions.extend(body_regions)
    all_regions.extend(extra_regions)

    title_text = _region_text(title_region) if title_region else ""
    title_hint = ""
    if title_region:
        title_hint = str(
            title_region.get("title_hint")
            or title_region.get("notes")
            or ""
        ).strip()[:120]

    subtitle_text = "\n".join(
        t for t in (_region_text(r) for r in subtitle_regions) if t
    )
    body_parts = [_region_text(r) for r in body_regions if _region_text(r)]
    body_text = "\n".join(body_parts)
    if title_text and body_text:
        # 逐段去掉段首标题回声，避免「标题+正文」粘连重复
        cleaned_parts = [
            _strip_title_prefix_from_body(title_text, part) or part
            for part in body_parts
        ]
        body_text = "\n".join(p for p in cleaned_parts if p)
    extra_text = "\n".join(
        t for t in (_region_text(r) for r in extra_regions) if t
    )

    unit_dir = direction
    for region in all_regions:
        if region.get("direction"):
            unit_dir = str(region.get("direction"))
            break

    return {
        "unit_id": unit_id,
        "kind": kind,
        "bound": bound,
        "bind_method": bind_method,
        "direction": unit_dir,
        "title_region": title_region,
        "subtitle_regions": subtitle_regions,
        "body_regions": body_regions,
        "regions": all_regions,
        "region_ids": [_region_id(r) for r in all_regions if _region_id(r)],
        "article_id": _article_id(title_region)
        if title_region
        else (_article_id(all_regions[0]) if all_regions else ""),
        "title_text": title_text,
        "title_hint": title_hint,
        "subtitle_text": subtitle_text,
        "body_text": body_text,
        "extra_text": extra_text,
        "ordered_text": "\n".join(
            p
            for p in (title_text, subtitle_text, body_text, extra_text)
            if p
        ),
    }


def _dedupe_titles(titles: Sequence[Dict], direction: str) -> Tuple[List[Dict], List[Dict]]:
    """相同标题文本只保留一个；短标题若是长标题的后缀/子串也视为重复。"""
    ordered = _sort_regions(titles, direction)
    kept: List[Dict] = []
    dupes: List[Dict] = []
    seen: Dict[str, Dict] = {}
    for title in ordered:
        key = _norm_title_key(_region_text(title))
        if not key:
            kept.append(title)
            continue
        if key in seen:
            dupes.append(title)
            continue
        seen[key] = title
        kept.append(title)

    # 第二遍：短标题是已保留长标题的子串/后缀 → 降为重复
    still: List[Dict] = []
    kept_keys = [_norm_title_key(_region_text(t)) for t in kept]
    for title in kept:
        key = _norm_title_key(_region_text(title))
        if not key:
            still.append(title)
            continue
        is_frag = False
        for other in kept_keys:
            if not other or other == key:
                continue
            if len(key) <= 8 and (other.endswith(key) or key in other):
                is_frag = True
                break
            if len(key) < len(other) * 0.55 and other.endswith(key):
                is_frag = True
                break
        if is_frag:
            dupes.append(title)
        else:
            still.append(title)
    return still, dupes


def _promote_fragments(regions: Sequence[Dict]) -> Tuple[List[Dict], List[Dict]]:
    """把极短孤立 region 从 title/body/ad 降为 metadata 碎片。"""
    normal: List[Dict] = []
    fragments: List[Dict] = []
    for region in regions:
        text = _region_text(region)
        lab = _label(region)
        if lab in TITLE_LABELS:
            if _is_fragment_text(text, as_title=True):
                frag = dict(region)
                frag["label"] = "metadata"
                frag["_fragment"] = True
                fragments.append(frag)
                continue
        elif lab in BODY_LABELS | SUBTITLE_LABELS | {"advertisement"}:
            if _is_fragment_text(text, as_title=False):
                frag = dict(region)
                frag["label"] = "metadata"
                frag["_fragment"] = True
                fragments.append(frag)
                continue
        elif lab in {"metadata", "masthead"} and _is_fragment_text(text, as_title=False):
            frag = dict(region)
            frag["_fragment"] = True
            fragments.append(frag)
            continue
        normal.append(region)
    return normal, fragments


def _redistribute_bodies_by_content(
    units: List[Dict],
    direction: str,
    warnings: List[str],
) -> List[Dict]:
    """内容亲和重绑：把错配/混栏段落抢回正确标题；填充空正文标题。"""
    articles = [
        u
        for u in units
        if u.get("kind") == "article" and u.get("title_region")
    ]
    if len(articles) < 2:
        return units

    page_titles = [
        _region_text(u["title_region"])
        for u in articles
        if _region_text(u.get("title_region") or {})
    ]

    # 收集 (owner_unit, paragraph_region)；含未绑定正文，避免错配段沦为 orphan
    pieces: List[Tuple[Optional[Dict], Dict]] = []
    unbound_units = [
        u
        for u in units
        if u.get("kind") == "unbound"
        and (u.get("body_regions") or u.get("extra_regions"))
    ]

    def _collect_pieces(owner: Optional[Dict], body: Dict) -> None:
        paras = _split_body_paragraphs(_region_text(body))
        if len(paras) <= 1:
            pieces.append((owner, body))
            return
        for idx, para in enumerate(paras):
            pieces.append((owner, _virtual_body_region(body, para, f"p{idx}")))

    for unit in articles:
        for body in list(unit.get("body_regions") or []):
            _collect_pieces(unit, body)
    for unit in unbound_units:
        for body in list(unit.get("body_regions") or []):
            _collect_pieces(None, body)
        for extra in list(unit.get("extra_regions") or []):
            if _label(extra) in BODY_LABELS or _is_soft_body_candidate(extra):
                _collect_pieces(None, extra)

    if not pieces:
        return units

    empty_ids = {
        u["unit_id"]
        for u in articles
        if not (u.get("body_text") or "").strip()
    }

    def best_title_for(body: Dict) -> Tuple[Optional[Dict], float]:
        scored: List[Tuple[float, int, Dict]] = []
        for unit in articles:
            aff = _content_affinity_delta(
                unit["title_region"],
                body,
                page_titles=page_titles,
            )
            # 同分时优先填空正文标题
            tie = 0 if unit["unit_id"] in empty_ids else 1
            scored.append((aff, tie, unit))
        scored.sort(key=lambda item: (item[0], item[1]))
        if not scored:
            return None, 999.0
        return scored[0][2], scored[0][0]

    # 重分配
    new_bodies: Dict[str, List[Dict]] = {
        u["unit_id"]: [] for u in articles
    }
    moved = 0
    for owner, body in pieces:
        target, aff = best_title_for(body)
        owner_aff = (
            _content_affinity_delta(
                owner["title_region"], body, page_titles=page_titles
            )
            if owner is not None
            else 999.0
        )
        # 强亲和命中，或明显优于当前主人；空标题可放宽抢夺
        take = False
        empty_bonus = (
            0.03
            if target is not None and target["unit_id"] in empty_ids
            else 0.0
        )
        if target is not None and aff <= -0.03:
            if owner is None or target["unit_id"] != owner["unit_id"]:
                if owner is None or aff <= owner_aff - 0.03 + empty_bonus:
                    take = True
            else:
                take = True  # 留在原主
        elif (
            target is not None
            and owner is not None
            and target["unit_id"] != owner["unit_id"]
            and aff <= owner_aff - 0.05 + empty_bonus
        ):
            take = True
        elif (
            target is not None
            and owner is None
            and aff <= -0.02
        ):
            take = True

        if take and target is not None:
            if owner is None or target["unit_id"] != owner.get("unit_id"):
                moved += 1
            # 绑定时去掉段首其它标题回声（OCR 子集）
            text = _region_text(body)
            cleaned = _strip_leading_title_echoes(text, page_titles)
            if cleaned != text and cleaned:
                body = dict(body)
                body["raw_text"] = cleaned
                body["final_region_text"] = cleaned
                body["text"] = cleaned
            new_bodies[target["unit_id"]].append(body)
        elif owner is not None:
            new_bodies[owner["unit_id"]].append(body)

    if moved:
        warnings.append(f"内容亲和重绑段落 {moved} 处")

    # 写回文章；清空已被吸干的 unbound 正文
    by_id = {u["unit_id"]: u for u in units}
    for unit in articles:
        bodies = _sort_regions(new_bodies.get(unit["unit_id"]) or [], direction)
        method = unit.get("bind_method") or "spatial"
        if bodies and method in {"unbound", "spatial_content"}:
            method = "content_repair"
        elif bodies and moved and method == "spatial":
            # 可能被段落重绑过，保留 spatial 标记即可
            pass
        refreshed = _compact_unit(
            unit_id=unit["unit_id"],
            kind="article",
            bound=bool(bodies) or bool(unit.get("subtitle_regions")),
            title_region=unit.get("title_region"),
            subtitle_regions=unit.get("subtitle_regions") or [],
            body_regions=bodies,
            extra_regions=[],
            direction=direction,
            bind_method=method if bodies else "unbound",
        )
        if not bodies and not (unit.get("subtitle_regions") or []):
            refreshed["bound"] = False
            refreshed["bind_method"] = "unbound"
        by_id[unit["unit_id"]].update(refreshed)

    # 未绑定单元：正文已被重绑则移除空壳
    remaining_units: List[Dict] = []
    for unit in units:
        if unit.get("kind") != "unbound":
            remaining_units.append(by_id.get(unit["unit_id"], unit))
            continue
        # 若其 body 已进入 pieces 重分配，则丢弃空 unbound
        still_bodies = []
        for body in list(unit.get("body_regions") or []):
            bid = _region_id(body)
            claimed = any(
                _region_id(b) == bid or str(_region_id(b)).startswith(f"{bid}::")
                for bodies in new_bodies.values()
                for b in bodies
            )
            if not claimed:
                still_bodies.append(body)
        still_extras = list(unit.get("extra_regions") or [])
        # extra 里被当正文吸走的也去掉
        still_extras = [
            e
            for e in still_extras
            if not any(
                _region_id(e)
                and (
                    _region_id(b) == _region_id(e)
                    or str(_region_id(b)).startswith(f"{_region_id(e)}::")
                )
                for bodies in new_bodies.values()
                for b in bodies
            )
        ]
        if not still_bodies and not still_extras and not (
            unit.get("subtitle_regions") or []
        ):
            continue
        remaining_units.append(
            _compact_unit(
                unit_id=unit["unit_id"],
                kind="unbound",
                bound=False,
                title_region=unit.get("title_region"),
                subtitle_regions=unit.get("subtitle_regions") or [],
                body_regions=still_bodies,
                extra_regions=still_extras,
                direction=direction,
                bind_method="unbound",
            )
        )
    return remaining_units


def _demote_empty_title_articles(
    units: List[Dict],
    direction: str,
    warnings: List[str],
) -> List[Dict]:
    """有标题无正文：降级进 metadata，禁止留空壳文章。"""
    kept: List[Dict] = []
    orphan_titles: List[Dict] = []
    for unit in units:
        if unit.get("kind") != "article":
            kept.append(unit)
            continue
        title = str(unit.get("title_text") or "").strip()
        body = str(unit.get("body_text") or "").strip()
        subtitle = str(unit.get("subtitle_text") or "").strip()
        if title and not body and not subtitle:
            warnings.append(f"空正文标题已降级: {title}")
            if unit.get("title_region"):
                orphan_titles.append(unit["title_region"])
            continue
        kept.append(unit)

    if not orphan_titles:
        return kept

    meta = next((u for u in kept if u.get("kind") == "metadata"), None)
    if meta is None:
        kept.append(
            _compact_unit(
                unit_id="metadata-demoted",
                kind="metadata",
                bound=True,
                title_region=None,
                subtitle_regions=[],
                body_regions=[],
                extra_regions=orphan_titles,
                direction=direction,
                bind_method="empty_title_demote",
            )
        )
    else:
        merged = list(meta.get("regions") or []) + orphan_titles
        meta.update(
            _compact_unit(
                unit_id=meta["unit_id"],
                kind="metadata",
                bound=True,
                title_region=None,
                subtitle_regions=[],
                body_regions=[],
                extra_regions=merged,
                direction=direction,
                bind_method=meta.get("bind_method") or "empty_title_demote",
            )
        )
    return kept


def bind_article_units(
    regions: Sequence[Dict],
    direction: str = "vertical-rtl",
) -> List[Dict]:
    """把 layout regions 绑成文章单元列表（已按阅读顺序排好）。

    绑定优先级：
    1) 空间紧邻（竖排：标题右侧、正文紧邻其左且 y 带重叠）；
    2) 同 article_id 仅作找不到空间邻接时的兜底。
    3) 弱内容亲和补绑 / 段落重分配；空正文标题降级。
    """
    regions = [dict(r) for r in (regions or []) if isinstance(r, dict)]
    if not regions:
        return []

    regions = _promote_mislabeled_titles(regions)
    regions, early_frags = _promote_fragments(regions)

    used: Set[str] = set()
    units: List[Dict] = []
    unit_counter = 0
    warnings: List[str] = []

    def next_id(prefix: str) -> str:
        nonlocal unit_counter
        unit_counter += 1
        return f"{prefix}-{unit_counter}"

    def claim(regs: Sequence[Dict]) -> None:
        for region in regs:
            rid = _region_id(region)
            if rid:
                used.add(rid)

    def unused(regs: Sequence[Dict]) -> List[Dict]:
        out = []
        for region in regs:
            rid = _region_id(region)
            if rid and rid in used:
                continue
            out.append(region)
        return out

    # —— 1) 独立类：报头/广告/图注/元数据；碎片并入 metadata，禁止单独成篇 ——
    fragments = list(early_frags)
    standalone = []
    for region in regions:
        lab = _label(region)
        if lab not in STANDALONE_LABELS:
            continue
        text = _region_text(region)
        if lab == "advertisement" and _is_soft_body_candidate(region):
            # 误标广告的长新闻：留给正文候选，不进 standalone
            continue
        if _is_fragment_text(text):
            frag = dict(region)
            frag["label"] = "metadata"
            frag["_fragment"] = True
            fragments.append(frag)
            continue
        standalone.append(region)

    by_key: Dict[str, List[Dict]] = {}
    for region in standalone:
        # 真实广告按 article_id 分桶；报头/元数据尽量合并，减少碎片篇
        lab = _label(region)
        if lab in {"masthead", "metadata"}:
            key = f"{lab}::page"
        else:
            key = f"{lab}::{_article_id(region) or _region_id(region)}"
        by_key.setdefault(key, []).append(region)

    if fragments:
        by_key.setdefault("metadata::fragments", []).extend(fragments)

    for key, group in by_key.items():
        kind = _label(group[0]) or "standalone"
        if key.startswith("metadata::"):
            kind = "metadata"
        claim(group)
        units.append(
            _compact_unit(
                unit_id=next_id(kind or "standalone"),
                kind=kind,
                bound=True,
                title_region=None,
                subtitle_regions=[],
                body_regions=[],
                extra_regions=group,
                direction=direction,
                bind_method="standalone",
            )
        )

    titles = [r for r in regions if _label(r) in TITLE_LABELS]
    # 碎片标题已在 promote 时剥离；再去重
    titles, title_dupes = _dedupe_titles(unused(titles), direction)
    if title_dupes:
        claim(title_dupes)
        warnings.append(f"重复标题去重 {len(title_dupes)} 个")
        # 并入 metadata，避免再独立成篇
        meta_unit = next(
            (u for u in units if u.get("kind") == "metadata"),
            None,
        )
        if meta_unit is None:
            units.append(
                _compact_unit(
                    unit_id=next_id("metadata"),
                    kind="metadata",
                    bound=True,
                    title_region=None,
                    subtitle_regions=[],
                    body_regions=[],
                    extra_regions=title_dupes,
                    direction=direction,
                    bind_method="title_dedupe",
                )
            )
        else:
            merged = list(meta_unit.get("regions") or []) + list(title_dupes)
            refreshed = _compact_unit(
                unit_id=meta_unit["unit_id"],
                kind="metadata",
                bound=True,
                title_region=None,
                subtitle_regions=[],
                body_regions=[],
                extra_regions=merged,
                direction=direction,
                bind_method="standalone",
            )
            meta_unit.update(refreshed)

    subtitles = [r for r in regions if _label(r) in SUBTITLE_LABELS]
    body_pool = _collect_body_candidates(regions)
    other = [
        r
        for r in regions
        if _label(r)
        not in STANDALONE_LABELS | TITLE_LABELS | SUBTITLE_LABELS | BODY_LABELS
        and not _is_soft_body_candidate(r)
    ]

    pending_titles = [t for t in _sort_regions(titles, direction) if _region_id(t) not in used]
    title_keys = {
        _norm_title_key(_region_text(t))
        for t in pending_titles
        if _norm_title_key(_region_text(t))
    }

    def _is_short_title_echo(body: Dict) -> bool:
        """短正文若像某标题残片/回声，则不参与空间主绑定。"""
        text = _region_text(body)
        if len(text) >= 24:
            return False
        key = _norm_title_key(text)
        if not key:
            return len(text) < 12
        for tk in title_keys:
            if not tk:
                continue
            # 正文几乎等于标题，或正文是标题的短前缀/标题是正文短前缀
            if key == tk:
                return True
            if key in tk and len(key) >= max(4, len(tk) - 2):
                return True
            if tk in key and len(key) <= len(tk) + 4:
                return True
        return False

    # —— 2) Pass A：全局空间贪心匹配（主） ——
    pair_scores: List[Tuple[float, Dict, Dict]] = []
    for title in pending_titles:
        aid = _article_id(title).lower()
        if (
            aid.startswith("ad-")
            or aid.startswith("advert")
            or "advertisement" in aid
        ):
            continue
        for body in unused(body_pool):
            if _is_short_title_echo(body):
                continue
            score = _spatial_body_score(title, body, direction)
            if score is None:
                continue
            pair_scores.append((score, title, body))
    pair_scores.sort(key=lambda item: item[0])

    title_primary: Dict[str, Dict] = {}
    body_owner: Dict[str, str] = {}
    for score, title, body in pair_scores:
        tid = _region_id(title)
        bid = _region_id(body)
        if not tid or not bid:
            continue
        if tid in title_primary or bid in body_owner:
            continue
        title_primary[tid] = body
        body_owner[bid] = tid

    for title in pending_titles:
        tid = _region_id(title)
        primary = title_primary.get(tid)
        if primary is None:
            continue
        # 主正文 + 尚未归属其他标题的候选，供续栏
        avail = [
            b
            for b in unused(body_pool)
            if body_owner.get(_region_id(b), tid) == tid
        ]
        matched_bodies = _pick_continuation_bodies(
            title, primary, avail, direction
        )
        for b in matched_bodies:
            body_owner[_region_id(b)] = tid
        matched_subs = [
            r
            for r in unused(subtitles)
            if _spatial_body_score(title, r, direction) is not None
        ]
        claim([title, *matched_subs, *matched_bodies])
        units.append(
            _compact_unit(
                unit_id=next_id("article"),
                kind="article",
                bound=True,
                title_region=title,
                subtitle_regions=matched_subs,
                body_regions=matched_bodies,
                extra_regions=[],
                direction=direction,
                bind_method="spatial",
            )
        )

    # —— 2b) 弱空间 + 强内容亲和：跨一栏补绑未命中标题 ——
    def _weak_spatial_content_score(title: Dict, body: Dict) -> Optional[float]:
        tbox = _as_bbox(title)
        bbox = _as_bbox(body)
        if tbox is None or bbox is None:
            return None
        if _is_short_title_echo(body):
            return None
        tcx, _ = _center(tbox)
        bcx, _ = _center(bbox)
        affinity = _content_affinity_delta(title, body)
        # 只要明显亲和（负 delta）才允许弱空间补绑
        if affinity > -0.03:
            return None
        if str(direction or "").startswith("horizontal"):
            if not _y_band_compatible(tbox, bbox) and abs(bcx - tcx) > 0.15:
                return None
            gap = max(0.0, bbox[1] - tbox[3])
            if gap > 0.22:
                return None
            return gap + affinity
        cx_gap = tcx - bcx
        if not _y_band_compatible(tbox, bbox):
            return None
        # 正左方（可跨约两栏），或几乎同栏（正文中心略偏右也可，版心标题常压在栏缝）
        left_ok = MIN_LEFT_CX_GAP <= cx_gap <= MAX_TITLE_BODY_CX_GAP * 2.0
        same_col_ok = abs(cx_gap) <= SAME_COLUMN_X * 1.6
        if not (left_ok or same_col_ok):
            return None
        if left_ok and bbox[2] > tbox[0] + X_GAP_TOL * 2 and not same_col_ok:
            return None
        return abs(cx_gap) + affinity

    for title in pending_titles:
        tid = _region_id(title)
        if tid in used:
            continue
        best: Optional[Tuple[float, Dict, Optional[Dict]]] = None
        # 候选：未占用 body，或占用者对正文亲和明显更差
        owner_unit = {
            _region_id(b): u
            for u in units
            if u.get("kind") == "article"
            for b in (u.get("body_regions") or [])
            if _region_id(b)
        }
        for body in body_pool:
            bid = _region_id(body)
            if not bid:
                continue
            score = _weak_spatial_content_score(title, body)
            if score is None:
                # 再放宽一档：左侧 + y 带 + 强亲和
                tbox = _as_bbox(title)
                bbox = _as_bbox(body)
                if tbox is None or bbox is None or _is_short_title_echo(body):
                    continue
                tcx, _ = _center(tbox)
                bcx, _ = _center(bbox)
                cx_gap = tcx - bcx
                if not (MIN_LEFT_CX_GAP <= cx_gap <= MAX_TITLE_BODY_CX_GAP * 2.2):
                    continue
                if not _y_band_compatible(tbox, bbox):
                    continue
                aff = _content_affinity_delta(title, body)
                if aff > -0.03:
                    continue
                score = cx_gap + aff
            steal_from = None
            if bid in body_owner and body_owner[bid] != tid:
                owner = owner_unit.get(bid)
                if owner is None or not owner.get("title_region"):
                    continue
                other_aff = _content_affinity_delta(owner["title_region"], body)
                my_aff = _content_affinity_delta(title, body)
                if my_aff >= other_aff - 0.03:
                    continue
                steal_from = owner
                score += 0.01
            elif bid in body_owner and body_owner[bid] == tid:
                pass
            elif bid in used:
                continue
            if best is None or score < best[0]:
                best = (score, body, steal_from)
        if best is None:
            continue
        _, body, steal_from = best
        if steal_from is not None:
            remain = [
                b
                for b in (steal_from.get("body_regions") or [])
                if _region_id(b) != _region_id(body)
            ]
            steal_from.update(
                _compact_unit(
                    unit_id=steal_from["unit_id"],
                    kind="article",
                    bound=bool(remain)
                    or bool(steal_from.get("subtitle_regions")),
                    title_region=steal_from.get("title_region"),
                    subtitle_regions=steal_from.get("subtitle_regions") or [],
                    body_regions=remain,
                    extra_regions=[],
                    direction=direction,
                    bind_method=steal_from.get("bind_method") or "spatial",
                )
            )
            # 释放占用
            used.discard(_region_id(body))
        matched_bodies = [body]
        # 同主题续段：未占用，或可从更差亲和的占用者处再抢
        for extra in body_pool:
            eid = _region_id(extra)
            if not eid or eid == _region_id(body):
                continue
            if _content_affinity_delta(title, extra) > -0.03:
                continue
            tbox = _as_bbox(title)
            bbox = _as_bbox(extra)
            if tbox is None or bbox is None:
                continue
            tcx, _ = _center(tbox)
            bcx, _ = _center(bbox)
            if not (MIN_LEFT_CX_GAP <= tcx - bcx <= MAX_TITLE_BODY_CX_GAP * 2.2):
                continue
            if not _y_band_compatible(tbox, bbox):
                continue
            if eid in body_owner and body_owner[eid] != tid:
                owner = owner_unit.get(eid)
                if owner is None or not owner.get("title_region"):
                    continue
                if _content_affinity_delta(title, extra) >= _content_affinity_delta(
                    owner["title_region"], extra
                ) - 0.03:
                    continue
                remain = [
                    b
                    for b in (owner.get("body_regions") or [])
                    if _region_id(b) != eid
                ]
                owner.update(
                    _compact_unit(
                        unit_id=owner["unit_id"],
                        kind="article",
                        bound=bool(remain)
                        or bool(owner.get("subtitle_regions")),
                        title_region=owner.get("title_region"),
                        subtitle_regions=owner.get("subtitle_regions") or [],
                        body_regions=remain,
                        extra_regions=[],
                        direction=direction,
                        bind_method=owner.get("bind_method") or "spatial",
                    )
                )
                used.discard(eid)
            elif eid in used:
                continue
            matched_bodies.append(extra)
        for b in matched_bodies:
            body_owner[_region_id(b)] = tid
        claim([title, *matched_bodies])
        units.append(
            _compact_unit(
                unit_id=next_id("article"),
                kind="article",
                bound=True,
                title_region=title,
                subtitle_regions=[],
                body_regions=_sort_regions(matched_bodies, direction),
                extra_regions=[],
                direction=direction,
                bind_method="spatial_content",
            )
        )

    # —— 3) Pass B：article_id 兜底（仅空间未命中的标题） ——
    for title in pending_titles:
        tid = _region_id(title)
        if tid in used:
            continue
        aid = _article_id(title)
        matched_bodies: List[Dict] = []
        matched_subs: List[Dict] = []
        bind_method = "unbound"
        if aid:
            matched_bodies = [
                r for r in unused(body_pool) if _article_id(r) == aid
            ]
            # soft-body（误标广告）通常 article_id 不同，不在此强绑
            matched_bodies = [
                r for r in matched_bodies if _label(r) in BODY_LABELS
            ]
            matched_subs = [
                r for r in unused(subtitles) if _article_id(r) == aid
            ]
        if matched_bodies or matched_subs:
            bind_method = "article_id"
            claim([title, *matched_subs, *matched_bodies])
            units.append(
                _compact_unit(
                    unit_id=next_id("article"),
                    kind="article",
                    bound=True,
                    title_region=title,
                    subtitle_regions=matched_subs,
                    body_regions=matched_bodies,
                    extra_regions=[],
                    direction=direction,
                    bind_method=bind_method,
                )
            )
        else:
            claim([title])
            units.append(
                _compact_unit(
                    unit_id=next_id("article"),
                    kind="article",
                    bound=False,
                    title_region=title,
                    subtitle_regions=[],
                    body_regions=[],
                    extra_regions=[],
                    direction=direction,
                    bind_method="unbound",
                )
            )

    # —— 4) 剩余副标题：就近标题单元或并入 metadata ——
    for sub in unused(subtitles):
        if _is_fragment_text(_region_text(sub)):
            claim([sub])
            warnings.append(f"副标题碎片并入 metadata: {_region_text(sub)[:20]}")
            meta_unit = next((u for u in units if u.get("kind") == "metadata"), None)
            if meta_unit is None:
                units.append(
                    _compact_unit(
                        unit_id=next_id("metadata"),
                        kind="metadata",
                        bound=True,
                        title_region=None,
                        subtitle_regions=[],
                        body_regions=[],
                        extra_regions=[sub],
                        direction=direction,
                        bind_method="fragment",
                    )
                )
            else:
                merged = list(meta_unit.get("regions") or []) + [sub]
                meta_unit.update(
                    _compact_unit(
                        unit_id=meta_unit["unit_id"],
                        kind="metadata",
                        bound=True,
                        title_region=None,
                        subtitle_regions=[],
                        body_regions=[],
                        extra_regions=merged,
                        direction=direction,
                        bind_method=meta_unit.get("bind_method") or "standalone",
                    )
                )
            continue
        best_unit = None
        best_score = None
        for unit in units:
            if unit.get("kind") != "article" or not unit.get("title_region"):
                continue
            score = _spatial_body_score(unit["title_region"], sub, direction)
            if score is None:
                continue
            if best_score is None or score < best_score:
                best_score = score
                best_unit = unit
        if best_unit is not None:
            claim([sub])
            best_unit["subtitle_regions"] = _sort_regions(
                list(best_unit.get("subtitle_regions") or []) + [sub],
                direction,
            )
            refreshed = _compact_unit(
                unit_id=best_unit["unit_id"],
                kind=best_unit["kind"],
                bound=True,
                title_region=best_unit.get("title_region"),
                subtitle_regions=best_unit["subtitle_regions"],
                body_regions=best_unit.get("body_regions") or [],
                extra_regions=[],
                direction=direction,
                bind_method=best_unit.get("bind_method") or "spatial",
            )
            best_unit.update(refreshed)
        else:
            claim([sub])
            units.append(
                _compact_unit(
                    unit_id=next_id("unbound"),
                    kind="unbound",
                    bound=False,
                    title_region=None,
                    subtitle_regions=[sub],
                    body_regions=[],
                    extra_regions=[],
                    direction=direction,
                    bind_method="unbound",
                )
            )

    # —— 5) 剩余正文：优先就近并入已绑单元；碎片并入 metadata；禁止极短独立成篇 ——
    remain_bodies = unused(body_pool) + unused(other)
    still_loose: List[Dict] = []
    for region in remain_bodies:
        text = _region_text(region)
        if _is_fragment_text(text):
            claim([region])
            meta_unit = next((u for u in units if u.get("kind") == "metadata"), None)
            if meta_unit is None:
                units.append(
                    _compact_unit(
                        unit_id=next_id("metadata"),
                        kind="metadata",
                        bound=True,
                        title_region=None,
                        subtitle_regions=[],
                        body_regions=[],
                        extra_regions=[region],
                        direction=direction,
                        bind_method="fragment",
                    )
                )
            else:
                merged = list(meta_unit.get("regions") or []) + [region]
                meta_unit.update(
                    _compact_unit(
                        unit_id=meta_unit["unit_id"],
                        kind="metadata",
                        bound=True,
                        title_region=None,
                        subtitle_regions=[],
                        body_regions=[],
                        extra_regions=merged,
                        direction=direction,
                        bind_method=meta_unit.get("bind_method") or "fragment",
                    )
                )
            continue

        # 尝试并入最近已绑定标题单元
        best_unit = None
        best_score = None
        for unit in units:
            if unit.get("kind") != "article" or not unit.get("title_region"):
                continue
            if not unit.get("bound"):
                continue
            score = _spatial_body_score(unit["title_region"], region, direction)
            if score is None:
                continue
            if best_score is None or score < best_score:
                best_score = score
                best_unit = unit
        if best_unit is not None and best_score is not None and best_score <= 0.18:
            claim([region])
            bodies = list(best_unit.get("body_regions") or []) + [region]
            best_unit.update(
                _compact_unit(
                    unit_id=best_unit["unit_id"],
                    kind="article",
                    bound=True,
                    title_region=best_unit.get("title_region"),
                    subtitle_regions=best_unit.get("subtitle_regions") or [],
                    body_regions=bodies,
                    extra_regions=[],
                    direction=direction,
                    bind_method=best_unit.get("bind_method") or "spatial",
                )
            )
            continue
        still_loose.append(region)

    remain_groups: Dict[str, List[Dict]] = {}
    for region in still_loose:
        aid = _article_id(region) or f"loose:{_region_id(region)}"
        remain_groups.setdefault(aid, []).append(region)
    for aid, group in remain_groups.items():
        # 整组仍是碎片则进 metadata
        if all(_is_fragment_text(_region_text(r)) for r in group):
            claim(group)
            warnings.append(f"未归属碎片并入 metadata: {aid}")
            meta_unit = next((u for u in units if u.get("kind") == "metadata"), None)
            if meta_unit is None:
                units.append(
                    _compact_unit(
                        unit_id=next_id("metadata"),
                        kind="metadata",
                        bound=True,
                        title_region=None,
                        subtitle_regions=[],
                        body_regions=[],
                        extra_regions=group,
                        direction=direction,
                        bind_method="fragment",
                    )
                )
            else:
                merged = list(meta_unit.get("regions") or []) + list(group)
                meta_unit.update(
                    _compact_unit(
                        unit_id=meta_unit["unit_id"],
                        kind="metadata",
                        bound=True,
                        title_region=None,
                        subtitle_regions=[],
                        body_regions=[],
                        extra_regions=merged,
                        direction=direction,
                        bind_method="fragment",
                    )
                )
            continue
        claim(group)
        units.append(
            _compact_unit(
                unit_id=next_id("unbound"),
                kind="unbound",
                bound=False,
                title_region=None,
                subtitle_regions=[],
                body_regions=[r for r in group if _label(r) in BODY_LABELS or _is_soft_body_candidate(r)],
                extra_regions=[
                    r
                    for r in group
                    if _label(r) not in BODY_LABELS and not _is_soft_body_candidate(r)
                ],
                direction=direction,
                bind_method="unbound",
            )
        )

    # —— 6) 内容亲和重绑（混栏段落/错配正文）+ 空标题降级 ——
    units = _redistribute_bodies_by_content(units, direction, warnings)
    units = _demote_empty_title_articles(units, direction, warnings)

    # —— 7) 阅读顺序 ——
    units.sort(key=lambda u: _unit_reading_key(u, direction))
    if warnings:
        for unit in units:
            unit.setdefault("bind_warnings", warnings)
    return units


def units_for_prompt(units: Sequence[Dict]) -> List[Dict]:
    """压缩为聚合 prompt 可用的轻量结构。"""
    compact = []
    for unit in units:
        kind = str(unit.get("kind") or "")
        bound = bool(unit.get("bound"))
        if kind == "article" and bound:
            note = "标题与正文已由版面几何锁定，请勿重新配对；同一 title_text 只输出一次"
        elif not bound:
            note = "未绑定单元：请保守处理，勿跨单元硬拼文字；勿给它安上其他单元的标题"
        elif kind in {"masthead", "metadata"}:
            note = (
                "报头/期号/碎片元数据：可并入一篇 masthead/metadata，"
                "禁止把「一」「期号残片」等拆成独立新闻文章"
            )
        else:
            note = "独立栏目：单独成篇，勿并入其他新闻；勿借用新闻标题"
        compact.append(
            {
                "unit_id": unit.get("unit_id"),
                "kind": kind,
                "bound": bound,
                "bind_method": unit.get("bind_method"),
                "direction": unit.get("direction"),
                "region_ids": unit.get("region_ids") or [],
                "article_id": unit.get("article_id") or "",
                "title_text": unit.get("title_text") or "",
                "title_hint": unit.get("title_hint") or "",
                "subtitle_text": unit.get("subtitle_text") or "",
                "body_text": unit.get("body_text") or "",
                "extra_text": unit.get("extra_text") or "",
                "ordered_text": unit.get("ordered_text") or "",
                "note": note,
            }
        )
    return compact

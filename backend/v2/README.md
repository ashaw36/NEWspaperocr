# v2 版面优先 OCR（backend/v2）

> 详细方案与实测见 [`docs/v2-版面优先识别方案.md`](../../docs/v2-版面优先识别方案.md)。

## 模块

| 文件 | 职责 |
|---|---|
| `layout.py` | 横线分带、自相关估栏距、竖排/横排判定、大标题扩展、overlay 渲染 |
| `engines.py` | 单栏 OCR 引擎：`qwen-vl-ocr`（主）/ 本地 RapidOCR（回退）；缓存、并发、超长/简体护栏 |
| `assemble.py` | 确定性拼接（不跨段猜句子）、标题检测、覆盖率、Markdown/JSON 输出 |
| `articles.py` | 文章级重组：DeepSeek 只返回 block 归属，正文由原文拼接；版面连续性校验 |
| `pipeline.py` | CLI 与单页流程编排 |

## 用法

```bash
cd backend

# 单页
python -m v2.pipeline ../testdata/page2.jpg --out ../output/v2 --engine qwen --workers 8

# 多页
python -m v2.pipeline page1.jpg page2.jpg --out ../output/v2

# 只跑本地 OCR（无 API key，速度慢、繁体竖排准确率低）
python -m v2.pipeline page2.jpg --out ../output/local --engine local

# 不做文章重组
python -m v2.pipeline page2.jpg --out ../output/raw --no-regroup
```

配置（`backend/.env`）：

```ini
QWEN_API_KEY=...
QWEN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
QWEN_MODEL=qwen-vl-ocr

DEEPSEEK_API_KEY=...
DEEPSEEK_MODEL=deepseek-chat
```

## 输出

```
out/page2/
  final.md        逐栏忠实誊录
  articles.md     文章级结果
  articles.json
  result.json     版面树 + 坐标
  overlay.jpg     版面 overlay
  report.json     统计
  review/         需人工核对段落的小图 + REVIEW.md
  .cache/         crop 哈希 -> OCR 文本，重跑零成本
```

## 设计约束（改代码前请先看）

1. **一栏一次调用**：不要把多栏裁进一张图喂 VLM；会串栏、会编造。
2. **模型不改字**：文章重组只输出 block id；正文永远来自 OCR。
3. **几何定顺序**：带从上到下、栏从右到左；不要用语言模型猜阅读顺序。
4. **超长即可疑**：一栏字数 ≈ 栏高 / 字高；显著超出必须切块重识别。
5. **不丢字**：未被归组的 block 进入「未归类」，不允许静默丢弃。

## 扩展点

- `make_engine()`：接 Claude/GPT 视觉只需实现 `recognize(crop) -> (text, conf)`。
- `build_layout_grid()`：可加人工修正的 pitch/offset 覆盖（UI 拖框）。
- `articles.regroup()`：可替换为规则 + 分类器的文章边界模型。

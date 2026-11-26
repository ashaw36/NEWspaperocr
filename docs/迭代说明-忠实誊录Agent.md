# 迭代说明：OCR 工具 → 忠实誊录 Agent（2026-11-25）

## 改了什么

在既有「逐列旋转 OCR + 视觉版面分区」骨架上，增加忠实誊录 Agent 层，吸收客户五条宪法与 6 阶段工作流精神。

| 阶段 | 内容 | Commit |
|------|------|--------|
| Phase 0 | DeepSeek-flash 字符级 spike（`/tmp`，未入库） | — |
| Phase 1 | 聚合/纠错 prompt 注入忠实誊录宪法；`□`→`〔待辨〕` | `219518a` |
| Phase 2 | 可选多引擎交叉、`glyph_arbiter` 候选约束仲裁、`P01-B01-C01-L01` 覆盖清单 | `267522a` |
| Phase 3 | `TranscriptionAgent` 最多 3 轮自检回炉；校勘报告 JSON/MD；export 接口 | 见 git log |

### Phase 0 spike 结论

- 合成清晰繁体字：exact **100%**
- 报纸真实 crop **开放辨认**：与 OCR 一致率偏低，但〔待辨〕行为健康
- **候选约束仲裁**：抽样 5/5 正确（含原先开放辨认失败的「要目」「丁名楠」）
- **决策**：Phase 2 采用「多引擎交叉为主 + 候选约束 VLM 为辅」；不做整页/开放式 VLM 转写

### 新增模块

- `backend/glyph_arbiter.py` — 候选约束字形仲裁（低置信→〔待辨〕）
- `backend/coverage.py` — 区域索引与覆盖核对
- `backend/transcription_agent.py` — 组装→自检→回炉循环
- `backend/collation_report.py` — 校勘与完整性报告

## 怎么用

1. 配置 `backend/.env` 的 `DEEPSEEK_API_KEY`（勿提交）。视觉模型默认 `deepseek-flash`。
2. 启动后端，上传 PDF，走默认 `columnwise` 流程（版面→逐列 OCR→Agent 聚合）。
3. 产物：
   - `corrected.json` / `corrected.txt` — 繁体誊录稿
   - `collation_report.json` / `collation_report.md` — 校勘报告
   - 下载：`GET /api/tasks/<id>/export/collation` 与 `.../collation-md`
4. 可选：安装 `requirements-paddle.txt` 后设 `OCR_MULTI_ENGINE=true`（默认尝试加载第二引擎；未装 Paddle 时静默单引擎）。
5. `correction_mode=conservative` 仍可启用繁→繁误识表（租酸→組織等）。

## 遗留问题

### 2026-11-26 已修复

1. **P0 虚增字符比误报（已修）**  
   根因：整页「誊录稿/OCR 字符比 > 1.35」在 raw 覆盖不全时会把 LLM 忠实补全误判为虚增，导致 3 轮空转。  
   修复：`self_check` 仅在 coverage **无 empty/missing/pending/ocr_failed** 时才启用整页字符比；否则依赖语义替换探针、未仲裁冲突、覆盖缺失。单测：`test_self_check_skips_inflation_when_raw_coverage_incomplete`。

2. **P1 单字级 crop 字形仲裁（已落地近似方案）**  
   确认：RapidOCR/Paddle `recognize` 块仅有**块级** bbox + 整块 score，无真单字检测框。  
   修复：`GlyphArbiter.arbitrate_low_confidence_chars` 按宽度/高度均分近似切字（`bbox_source=approximate`），对低置信且落在形近表的字做候选约束 VLM 仲裁；候选外一律〔待辨〕。`workflow._ocr_regions_columnwise` 已接入。  
   **未修干净**：近似切分在密字/竖排歪斜时可能裁偏；无引擎真单字框前精度有限。目录人名等仍需人工核。

3. **P2 校勘报告原件基本信息（已修）**  
   `extract_document_meta` 识别 masthead/报头（否则 order 最前有字区），LLM 优先、启发式兜底抽取刊名/日期/版次；失败保留〔待辨〕。Agent 写入 `collation_report.document`。

4. **P3 metadata 误标无解释 empty（已修）**  
   根因：layout 划出区域后 OCR 跑了但可能无字；`mark_transcribed` 静默 `empty`，且 empty 不破坏 `check.ok`。  
   修复：裁切墨迹检测 → 有墨无字标 `ocr_failed`（破坏 ok + 覆盖可疑 warning）；无墨 `empty` 但带 `empty_reason`，内容标签 empty 必出解释性 warning。  
   真页抽检（1945-01-01(1).pdf p1，CV layout）：本跑次未划出 metadata 区、14 区均有字；逻辑由单测覆盖 r13 场景。

### 仍待人工复验 / 未动

1. PaddleOCR 当前环境未安装，多引擎交叉在生产需另装依赖后才生效。
2. Agent 自检仍是启发式，不能替代人工回原图。
3. 端到端仍受 RapidOCR 竖排繁体固有错字率制约；VLM 只兑冲突/低置信形近字，不重做整页转写。
4. 「无换行」依赖聚合 prompt 保留栏/段层次，需真页肉眼回归。
5. 端到端（1945 現代週刊 p1）人名（丁名楠等）、近似单字裁切兑正率，请阿肖用真页+视觉模型复验。
6. 报头抽取在无 masthead 标签、刊名被拆到多区时，启发式可能仍〔待辨〕——需真页看校勘报告 document 栏。

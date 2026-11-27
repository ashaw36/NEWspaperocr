# 誊录稿修复验证报告（C）

## 单测
`.venv/bin/python -m pytest backend/tests -q` → **124 passed**（基线 107，新增 A/B 覆盖）

## Live 重跑
命令：`printf '2\n6\n8\n12\n14\n21\n' | xargs -P 3 -I {} .venv/bin/python backend/run_page.py {}`

| 页 | 结果 | 说明 |
|----|------|------|
| 2 | DONE | task `0a0b942f…` |
| 6 | DONE | task `7ba7b32d…` |
| 8/12/14/21 | NO_CORRECTED | DeepSeek 返回「账户余额不足」；OCR 已完成但 AI 聚合失败 |

余额在并行重跑中耗尽后，文本 ping 亦失败。8/12/14/21 的 `full_ocr/page_XXX.txt` 改由历史 `corrected.json` 经 `choose_transcript_text` 离线重写（验证修复点 A）。

## 字数对比（before = 修复前 full_ocr）

| 页 | before | after | Δ | 来源 | 验收点 |
|----|--------|-------|---|------|--------|
| 6 | 70 | 921 | +851 | live | 含三篇正文（科學精神/北京人/讀者園地）✓ |
| 8 | 399 | 1622 | +1223 | offline-A | 明显长于旧 1137/399 片段 ✓ |
| 12 | 1501 | 1506 | +5 | offline-A | 含「國際瑣聞」标题分节 ✓ |
| 2 | 1456 | 1047 | -409 | live | 旧稿大量〔待辨〕注水；新稿有效汉字更多 |
| 14 | 1364 | 1364 | 0 | offline-A | 持平 |
| 21 | 1824 | 1826 | +2 | offline-A | 持平 |
| 1/3 | — | — | — | offline check | chosen ≥ corrected_text，无缩短 ✓ |


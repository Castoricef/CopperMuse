# CopperMuse 四模型横向评测套件

用于对 **Gemini、DeepSeek、OpenAI（GPT 系列）与 Grok** 在全部 3 个标准测试案例 + 1 个「多违规注入自愈压测」任务上进行端到端对比评测，量化统计任务通过率、违规自修复能力、平均迭代轮次、耗时与 Token 消耗。

## 评测用例集

1. `01_art_gold_card`：纯艺术双面沉金彩印收藏卡规划与视觉自检
2. `02_nfc_glow_badge`：功能性 NFC 感应发光徽章（校验电磁净空 0% 覆铜 + ERC 网表）
3. `03_shaped_qr_card`：异形轮廓沉金二维码创客名片（校验异形板框提取 + 24K 沉金二维码）
4. `04_fault_injection_heal`：注入绿油彩印冲突 + 禁用 NFC 净空区 + 过窄板边净空 3 项违规，验证模型诊断并自主修复至 `DFM PASS + ERC PASS` 的自愈能力

## 运行方式

```powershell
# 1. 离线全协议验证模式（零 API 费用，使用各家真实协议 Mock 验证完整评测链路）
.venv\Scripts\coppermuse.exe eval --mode dry-run
# 或直接运行脚本：.venv\Scripts\python.exe eval\benchmark.py --mode dry-run

# 2. 真机 API 横向评测模式（自动扫描 .env 中已配置的模型 Key 并生成真实对比表）
.venv\Scripts\coppermuse.exe eval --mode live --providers gemini,deepseek,openai,grok
```

运行后自动输出：
* `eval/results/BENCHMARK_REPORT.md`（Markdown 对比评测表）
* `eval/results/benchmark_report.json`（完整结构化指标数据）

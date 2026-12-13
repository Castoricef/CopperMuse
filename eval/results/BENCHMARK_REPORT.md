# SilkForge 四模型横向评测报告

- **评测模式**：`dry-run`
- **生成时间**：`2026-12-14 00:43:43`
- **渲染分辨率**：`160 DPI`

## 综合表现对比表

| 模型厂商 (Provider) | 模型标识 (Model) | 任务通过率 | 违规自愈通过 | 平均迭代轮次 | 平均耗时 (ms) | 总 Token 消耗 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **gemini** | `gemini-2.5-pro` | 4/4 (100%) | PASS | 1.25 | 2422.3 | 4680 |
| **deepseek** | `deepseek-chat` | 4/4 (100%) | PASS | 1.25 | 1504.3 | 4000 |
| **openai** | `gpt-4o` | 4/4 (100%) | PASS | 1.25 | 2055.5 | 4520 |
| **grok** | `grok-2-vision-latest` | 4/4 (100%) | PASS | 1.25 | 2079.3 | 4720 |

## 分用例明细

| Provider | 用例 ID | 结果 | DFM | ERC | 迭代轮次 | 触发自愈 | 耗时 (ms) | Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| gemini | `01_art_gold_card` | PASS | PASS | - | 1 | No | 2743.9 | 1170 |
| gemini | `02_nfc_glow_badge` | PASS | PASS | PASS | 1 | No | 2035.2 | 1170 |
| gemini | `03_shaped_qr_card` | PASS | PASS | - | 1 | No | 2889.2 | 1170 |
| gemini | `04_fault_injection_heal` | PASS | PASS | PASS | 2 | Yes | 2020.9 | 1170 |
| deepseek | `01_art_gold_card` | PASS | PASS | - | 1 | No | 1392.6 | 1000 |
| deepseek | `02_nfc_glow_badge` | PASS | PASS | PASS | 1 | No | 952.2 | 1000 |
| deepseek | `03_shaped_qr_card` | PASS | PASS | - | 1 | No | 1921.7 | 1000 |
| deepseek | `04_fault_injection_heal` | PASS | PASS | PASS | 2 | Yes | 1750.9 | 1000 |
| openai | `01_art_gold_card` | PASS | PASS | - | 1 | No | 2168.4 | 1130 |
| openai | `02_nfc_glow_badge` | PASS | PASS | PASS | 1 | No | 1684.5 | 1130 |
| openai | `03_shaped_qr_card` | PASS | PASS | - | 1 | No | 2483.8 | 1130 |
| openai | `04_fault_injection_heal` | PASS | PASS | PASS | 2 | Yes | 1885.4 | 1130 |
| grok | `01_art_gold_card` | PASS | PASS | - | 1 | No | 2130.3 | 1180 |
| grok | `02_nfc_glow_badge` | PASS | PASS | PASS | 1 | No | 1702.9 | 1180 |
| grok | `03_shaped_qr_card` | PASS | PASS | - | 1 | No | 2544.1 | 1180 |
| grok | `04_fault_injection_heal` | PASS | PASS | PASS | 2 | Yes | 1939.8 | 1180 |

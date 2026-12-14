# CopperMuse 四模型横向评测报告

- **评测模式**：`dry-run`
- **生成时间**：`2026-12-14 09:22:22`
- **渲染分辨率**：`160 DPI`

## 综合表现对比表

| 模型厂商 (Provider) | 模型标识 (Model) | 任务通过率 | 违规自愈通过 | 平均迭代轮次 | 平均耗时 (ms) | 总 Token 消耗 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **gemini** | `gemini-2.5-pro` | 4/4 (100%) | PASS | 1.25 | 2314.4 | 4680 |
| **deepseek** | `deepseek-chat` | 4/4 (100%) | PASS | 1.25 | 1877.5 | 4000 |
| **openai** | `gpt-4o` | 4/4 (100%) | PASS | 1.25 | 2301.2 | 4520 |
| **grok** | `grok-2-vision-latest` | 4/4 (100%) | PASS | 1.25 | 2188.3 | 4720 |

## 分用例明细

| Provider | 用例 ID | 结果 | DFM | ERC | 迭代轮次 | 触发自愈 | 耗时 (ms) | Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| gemini | `01_art_gold_card` | PASS | PASS | - | 1 | No | 2570.6 | 1170 |
| gemini | `02_nfc_glow_badge` | PASS | PASS | PASS | 1 | No | 1852.4 | 1170 |
| gemini | `03_shaped_qr_card` | PASS | PASS | - | 1 | No | 2660.8 | 1170 |
| gemini | `04_fault_injection_heal` | PASS | PASS | PASS | 2 | Yes | 2173.7 | 1170 |
| deepseek | `01_art_gold_card` | PASS | PASS | - | 1 | No | 2111.6 | 1000 |
| deepseek | `02_nfc_glow_badge` | PASS | PASS | PASS | 1 | No | 1232.0 | 1000 |
| deepseek | `03_shaped_qr_card` | PASS | PASS | - | 1 | No | 2118.0 | 1000 |
| deepseek | `04_fault_injection_heal` | PASS | PASS | PASS | 2 | Yes | 2048.3 | 1000 |
| openai | `01_art_gold_card` | PASS | PASS | - | 1 | No | 2452.2 | 1130 |
| openai | `02_nfc_glow_badge` | PASS | PASS | PASS | 1 | No | 1644.5 | 1130 |
| openai | `03_shaped_qr_card` | PASS | PASS | - | 1 | No | 2422.9 | 1130 |
| openai | `04_fault_injection_heal` | PASS | PASS | PASS | 2 | Yes | 2685.3 | 1130 |
| grok | `01_art_gold_card` | PASS | PASS | - | 1 | No | 2690.4 | 1180 |
| grok | `02_nfc_glow_badge` | PASS | PASS | PASS | 1 | No | 1675.8 | 1180 |
| grok | `03_shaped_qr_card` | PASS | PASS | - | 1 | No | 2490.4 | 1180 |
| grok | `04_fault_injection_heal` | PASS | PASS | PASS | 2 | Yes | 1896.8 | 1180 |

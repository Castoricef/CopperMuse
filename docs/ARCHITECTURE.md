# CopperMuse 系统架构设计

> 面向嘉立创彩色丝印与 24K 沉金工艺的多模态功能性 PCB 自主创作智能体

## 1. 总体架构与双闭环工作流

CopperMuse 采用 **「大模型视觉规划/反思决策 + Python 确定性几何/射频工具链 + 嘉立创 EDA CLI / `.eprj3` 工程底座」** 分层架构，避免大模型直接手写裸坐标产生幻觉，同时保留端到端自主规划、视觉自检与故障自愈能力。

```mermaid
flowchart TD
    IN["用户需求 + 参考插画 (正面/背面)"] --> PROF["确定性图像画像<br/>(透明轮廓/暖金色度/边密度)"]
    PROF --> PLAN["Stage 1: 多模态工艺规划 Agent<br/>(Gemini / OpenAI / Grok / DeepSeek)"]
    PLAN --> SCHEMA["结构化 PCBDesignPlan (Pydantic)"]

    SCHEMA --> SYN_NFC["NFC 13.56MHz 微电路合成<br/>Wheeler电感 + ST25DV04KC + 电磁净空"]
    SCHEMA --> SYN_VIS["图像工艺分层 & 矢量提取<br/>彩印镂空 / 24K沉金 / 含孔洞POLY / 异形板框"]
    SCHEMA --> SYN_QR["ISO/IEC 18004 24K 沉金二维码<br/>RS纠错 + 4模块白油静区"]

    SYN_NFC --> EPRJ[".eprj3 V3 工程写入器<br/>sch/*.esch2 + pcb/*.epcb2 + BOM/CPL"]
    SYN_VIS --> EPRJ
    SYN_QR --> EPRJ

    EPRJ --> LOOP_A["闭环 A: 硬规则校验<br/>确定性 DFM + NFC ERC + lceda-pro CLI DRC"]
    LOOP_A -->|"存在致命违规"| REPAIR["Stage 4: 推理自愈反思器<br/>生成最小 PlanPatch 补丁"]
    LOOP_A -->|"硬规则 0 报错"| LOOP_B["闭环 B: 多模态视觉自检<br/>2x2 工程分色质检图 -> VisualCritique"]
    LOOP_B -->|"视觉未达标"| REPAIR
    REPAIR -->|"应用安全校验补丁并重试"| SCHEMA
    LOOP_B -->|"DFM/ERC 通过且视觉批准"| OUT["输出可打样 .eprj3 + agent_trace.json + 制板文件"]
```

## 2. 四大模型统一适配与节点路由

所有大模型通过 [src/coppermuse/llm/](../src/coppermuse/llm/__init__.py) 统一接口接入，支持按节点（`vision` / `reasoning` / `critic`）自由组合，并自动采集延迟与 Token 统计供 [eval/benchmark.py](../eval/benchmark.py) 横向评测：

| Provider | 协议适配方式 | 默认模型 | 多模态图像 | JSON 结构化 | 典型角色定位 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Gemini** | 原生 REST (`x-goog-api-key`) / 兼容代理自动切换 | `gemini-2.5-pro` | 支持 | 支持 | 视觉工艺规划 / 2D 质检 Critic |
| **DeepSeek** | OpenAI 兼容协议 + 能力守卫 | `deepseek-chat` | 自动降级为量化图像画像 | 支持 | DFM 违规诊断与自修复推理 |
| **OpenAI** | OpenAI 官方协议 | `gpt-4o` | 支持 | 支持 | 多模态规划与对比基准 |
| **Grok** | xAI OpenAI 兼容协议 | `grok-2-vision-latest` | 支持 | 支持 | 多模态与自愈能力横向验证 |

## 3. 嘉立创彩印 + 24K 沉金确定性工艺约束

由 [src/coppermuse/vision/dfm.py](../src/coppermuse/vision/dfm.py) 实现量化校验，任何违反均返回实测值、工艺阈值与修复建议：

1. **白油基板约束**：启用嘉立创彩色丝印时强制校验 `soldermask_color == "white"`。
2. **沉金铜皮配对**：每处 24K 沉金阻焊开窗（`TopSolderMaskLayer` / `BottomSolderMaskLayer`）必须严格配对底层信号铜皮（`TopLayer` / `BottomLayer`），防止裸露 FR4 基材。
3. **几何形态学调理**：通过欧氏距离变换（EDT）与形态学开闭处理，确保最小露金特征 ≥ 0.25 mm、相邻露金岛最小阻焊桥 ≥ 0.25 mm、板边净空 ≥ 0.35 mm，并将彩印层沿露金外扩 0.15 mm 自动镂空实现 0.0% 重叠。
4. **含孔洞矢量提取**：采用有向边界追踪区分外轮廓（顺时针）与内部镂空孔洞（逆时针），保证沉金边框与同心环在写入 `.eprj3` 时不发生误填充。

## 4. 功能性硬件模板与 `.eprj3` 工程底座

* **`.eprj3` V3 日志文档引擎**（[src/coppermuse/eda/eprj3.py](../src/coppermuse/eda/eprj3.py)）：严格对齐嘉立创 EDA 专业版 V4.1.128 的目录结构（`<Name>/<Name>.eprj3` 清单、`sch/Schematic1/{Schematic1.ecfg,P1.esch2}`、`pcb/PCB1.epcb2`）与 `{envelope}||{payload}|` 追加式日志规范，支持递增 `ticket` 最终一致性归并、空串墓碑删除、文档压实及官方 `lceda-pro format validate` 零报错校验。
* **EDA CLI / MCP 桥接**（[src/coppermuse/eda/cli_bridge.py](../src/coppermuse/eda/cli_bridge.py)）：封装 `lceda-pro`（`>= V4.1.70`，实测验证于 `V4.1.128`）的 `doctor`、`mode query`、`format validate`、`open --headless`、`session`（含 `--destroy true` 自动回收）、`invoke`（执行 `eda.pcb_Drc.checkDetailed` 与 `eda.pcb_ManufactureData.getGerberFile` 彩印 Gerber 导出）及 `--mcp stdio` 接口。
* **NFC 13.56 MHz 感应发光模板**（[src/coppermuse/templates/nfc_glow.py](../src/coppermuse/templates/nfc_glow.py)）：使用 Modified Wheeler 公式计算平面矩形螺旋线圈电感并匹配 E12 调谐电容；锁定 `ST25DV04KC-IE8S3`（`C5221752`）0° 正常焊接引脚定义，自动生成 18 颗 IPC-7351 SMD 焊盘、0Ω 射频调谐桥 `R2`（`C21189`）与无交叉平面布线，并向正反面注入强制 `REGION PROHIBIT` 电磁净空区（0% 装饰覆铜）。
* **24K 沉金二维码模板**（[src/coppermuse/templates/enig_qr.py](../src/coppermuse/templates/enig_qr.py)）：零依赖纯 Python ISO/IEC 18004 编码器（GF(256) RS 纠错 + 8 掩膜优选 + BCH(15,5) 格式信息），自动强制 4 模块高对比静区与 ≥ 0.35 mm 模块宽。

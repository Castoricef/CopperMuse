# CopperMuse — 面向彩色丝印与沉金工艺的多模态功能性 PCB 创作 Agent

> 嘉立创 EDA × OSHWHub「AI 驱动硬件开发 · 工具生态热身赛」（AI Agent 赛道）参赛项目

## 项目简介

**CopperMuse** 以 **嘉立创 EDA 专业版 CLI（MCP 服务）** 与 **`.eprj3` 纯文本工程格式** 为底座，构建统一的多模型接入与路由层，适配 **Gemini、DeepSeek、OpenAI（GPT 系列）与 Grok** 四大主流大模型，实现从「参考图 + 自然语言需求」到「符合嘉立创彩印/沉金工艺规范、可直接打样的功能性 PCB 工程」的端到端自动化生成。

## 核心工作流闭环

```mermaid
flowchart LR
    A["输入: 参考图 + 需求描述"] --> B["多模态工艺规划 Agent<br/>(彩印/沉金/铜皮/功能区拆解)"]
    B --> C["Python 确定性工具链<br/>(图像分层/矢量板框/NFC净空约束)"]
    C --> D["EDA CLI / .eprj3 生成器<br/>(多层写入 + 微电路模板合成)"]
    D --> E["双闭环校验<br/>CLI ERC/DRC + 2D/3D 渲染视觉自检"]
    E -->|"发现违规或视觉瑕疵"| B
    E -->|"零致命报错且视觉达标"| F["输出可打样 .eprj3 + Gerber/BOM"]
```

## 多模型适配规划

统一封装模型 Provider 与节点路由（视觉理解 / 规则推理 / 渲染质检可按需组合）：

- **Gemini**（Google）：多模态视觉规划与 2D/3D 渲染自检
- **DeepSeek**：结构化工艺参数推理与自修复决策
- **OpenAI（GPT 系列）**：多模态理解与工具调用基准对比
- **Grok（xAI）**：OpenAI 兼容接入与多模型横向评测验证

## 目录结构

```text
CopperMuse/
├── docs/                   # 架构设计、目标验收表（ACCEPTANCE_CRITERIA.md）
├── src/coppermuse/
│   ├── llm/                # 统一多模型适配层（Gemini / DeepSeek / OpenAI / Grok）
│   ├── agent/              # 规划、反思自检与闭环编排
│   ├── eda/                # lceda-pro CLI / MCP 桥接与 .eprj3 读写
│   ├── vision/             # 彩印分层、沉金开窗、异形板框矢量提取
│   └── templates/          # NFC 感应发光电路、沉金二维码等微电路模板
├── examples/               # 3 个端到端可复现测试案例
│   ├── 01_art_gold_card/   # 纯艺术双面沉金彩印收藏卡
│   ├── 02_nfc_glow_badge/  # 功能性 NFC 感应发光徽章（含电磁净空避让）
│   └── 03_shaped_qr_card/  # 异形轮廓沉金二维码创客名片
├── eval/                   # 四模型横向评测脚本与报告
└── tests/                  # 单元测试与端到端回归测试
```

## 快速开始

```powershell
# 1. 复制环境变量模板并填入需要启用的模型 API Key（Gemini / DeepSeek / OpenAI / Grok）
Copy-Item .env.example .env

# 2. 创建虚拟环境并安装开发包
python -m venv .venv --system-site-packages
.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .

# 3. 环境自检（检查四模型配置、节点路由与 lceda-pro CLI/MCP 连通状态）
.venv\Scripts\coppermuse.exe doctor

# 4. 离线验证 `.eprj3` 工程创建、结构解析与官方格式校验
.venv\Scripts\coppermuse.exe eprj3 init outputs\DemoCard --name DemoCard
.venv\Scripts\coppermuse.exe eprj3 inspect outputs\DemoCard
.venv\Scripts\coppermuse.exe eprj3 validate outputs\DemoCard

# 5. 一键复现全部 3 个标准测试案例（输出 .eprj3 + DFM/ERC 报告 + BOM/CPL + 2D 质检图）
.venv\Scripts\python.exe examples\01_art_gold_card\run_example.py
.venv\Scripts\python.exe examples\02_nfc_glow_badge\run_example.py
.venv\Scripts\python.exe examples\03_shaped_qr_card\run_example.py

# 5b. 连通嘉立创 EDA 专业版客户端（半离线/离线模式）执行真机格式校验 + 无头 PCB DRC + 彩印 Gerber 导出
.venv\Scripts\coppermuse.exe eda-verify outputs\01_art_gold_card\CelestialFirefly --export-gerber outputs\01_art_gold_card\Gerber_CelestialFirefly.zip
.venv\Scripts\coppermuse.exe eda-verify outputs\02_nfc_glow_badge\FireflyNFCBadge --export-gerber outputs\02_nfc_glow_badge\Gerber_FireflyNFCBadge.zip
.venv\Scripts\coppermuse.exe eda-verify outputs\03_shaped_qr_card\MakerCrestQR --export-gerber outputs\03_shaped_qr_card\Gerber_MakerCrestQR.zip

# 6. 运行多模态 AI Agent 双闭环创作（规划 -> 分层合成 -> DFM/ERC/CLI 校验 + 视觉自检 -> 自主修复）
.venv\Scripts\coppermuse.exe create `
  --front examples\02_nfc_glow_badge\assets\badge_front.png `
  --back examples\02_nfc_glow_badge\assets\badge_back.png `
  --prompt "制作 85.6x54mm NFC 13.56MHz 感应发光徽章，白油沉金彩印并强制开启电磁净空区" `
  --out outputs\AgentNfcBadge `
  --cli-drc

# 7. 运行四模型横向评测（支持 --mode dry-run 离线全协议验证 或 --mode live 真机评测）
.venv\Scripts\python.exe eval\benchmark.py --mode dry-run

# 8. 运行完整单元测试（同时兼容 unittest 与 pytest）
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 文档、验收与评测

- 系统架构设计：[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- 目标验收清单：[docs/ACCEPTANCE_CRITERIA.md](docs/ACCEPTANCE_CRITERIA.md)
- 四模型横向评测说明：[eval/README.md](eval/README.md)

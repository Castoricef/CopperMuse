# 案例 1：纯艺术双面沉金彩印收藏卡

## 验收目标

输入参考插画与工艺需求，自动规划并生成 **2 层白油 + 24K 沉金开窗 + 双面彩色丝印**（`85.6 × 54.0 mm`，`R=3.0 mm` 圆角标准卡片尺寸）的 `.eprj3` 工程，满足嘉立创彩印/沉金 DFM 规范（最小露金特征、最小阻焊桥、板边净空、彩印与沉金零重叠、每处沉金配对底层铜皮），输出 2D 仿真渲染图、4 宫格工程分色检查图及可打样 `.eprj3` 工程。

## 一键复现步骤

在项目根目录执行：

```powershell
# 方式 A：运行完整双面案例脚本（自动生成内置参考插画并构建双面 .eprj3）
.venv\Scripts\python.exe examples\01_art_gold_card\run_example.py

# 方式 B：使用 CopperMuse CLI 直接处理任意自定义双面插画
.venv\Scripts\coppermuse.exe build-card `
  --front examples\01_art_gold_card\assets\sample_front.png `
  --back examples\01_art_gold_card\assets\sample_back.png `
  --out outputs\01_art_gold_card\CelestialFirefly.eprj3 `
  --name CelestialFirefly

# 检查生成的 .eprj3 工程结构与图元数量
.venv\Scripts\coppermuse.exe eprj3 inspect outputs\01_art_gold_card\CelestialFirefly.eprj3
```

## 预期产出物

运行完成后将在 `outputs/01_art_gold_card/CelestialFirefly.eprj3/` 生成：

* `project.json` & `CelestialFirefly.eprj3`（V3 工程索引与工艺元数据）
* `pcb/PCB1.epcb2`（含圆角 `BoardOutLine`、正反面 `TopColorSilkLayer`/`BottomColorSilkLayer` 图像记录，以及成对写入的 `TopLayer`/`TopSolderMaskLayer`、`BottomLayer`/`BottomSolderMaskLayer` 含镂空孔洞 `POLY` 矢量沉金图元）
* `dfm_report.json`（量化 DFM 预检报告，`passed: true`、`error_count: 0`）
* `assets/preview_top.png`、`assets/preview_bottom.png`（双面 2D 沉金彩印仿真预览）
* `assets/inspection_sheet_top.png`、`assets/inspection_sheet_bottom.png`（2×2 工程分色与矢量质检图）

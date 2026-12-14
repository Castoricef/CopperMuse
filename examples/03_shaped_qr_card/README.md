# 案例 3：异形轮廓沉金二维码创客名片

## 验收目标

从透明背景异形插画自动提取 CNC 异形切割板框（`outline_mode="shaped_alpha"`），沿异形轮廓自动生成等距内缩 24K 沉金装饰边框，并在背面合成符合 ISO/IEC 18004 标准的可扫码 **24K 沉金二维码**（最小模块宽度 ≥ 0.55 mm + 4 模块白油高对比静区 + 底层铜皮配对），全套通过嘉立创 DFM 校验并输出 `.eprj3` 工程与双面 4 宫格工程质检图。

## 一键复现步骤

```powershell
# 方式 A：运行案例 3 完整脚本（默认编码 https://oshwhub.com/coppermuse）
.venv\Scripts\python.exe examples\03_shaped_qr_card\run_example.py

# 方式 B：通过 CopperMuse CLI 为任意异形图 + 自定义链接生成沉金二维码名片
.venv\Scripts\coppermuse.exe build-qr-card `
  --front examples\03_shaped_qr_card\assets\shield_front.png `
  --back examples\03_shaped_qr_card\assets\shield_back.png `
  --url "https://oshwhub.com/coppermuse" `
  --out outputs\03_shaped_qr_card\MakerCrestQR `
  --name MakerCrestQR

# 检查生成的 .eprj3 工程结构、官方格式校验与真机 DRC + 彩印 Gerber 导出
.venv\Scripts\coppermuse.exe eprj3 inspect outputs\03_shaped_qr_card\MakerCrestQR
.venv\Scripts\coppermuse.exe eprj3 validate outputs\03_shaped_qr_card\MakerCrestQR
.venv\Scripts\coppermuse.exe eda-verify outputs\03_shaped_qr_card\MakerCrestQR --export-gerber outputs\03_shaped_qr_card\Gerber_MakerCrestQR.zip
```

## 预期产出物

* `outputs/03_shaped_qr_card/MakerCrestQR/`
  * `pcb/PCB1.epcb2`（自动提取的异形 `BOARD`/`LINE` 板框 + 正反面 `OBJ` 彩印图像 + 水平合并优化后的精确 24K 沉金二维码矩形 `FILL` 对，真机 DRC 0 违规）
  * `dfm_report.json`（`passed: true`，彩印与沉金 0% 重叠、模块宽 ≥ 0.62 mm、板边净空达标）
  * `assets/preview_top.png`、`assets/preview_bottom.png`、`assets/inspection_sheet_*.png`
  * `../Gerber_MakerCrestQR.zip`（真机导出的嘉立创彩印 Gerber，含 `.FCTS`/`.FCBS`/`.FCBO` 及各铜皮/阻焊/异形板框层）

# 案例 2：功能性 NFC 感应发光徽章 / 卡片

## 验收目标

正面采用彩色丝印 + 两侧局部 24K 沉金开窗，背面自动排布 **13.56 MHz 平面螺旋 NFC 天线线圈 + `ST25DV04KC-IE8S3`（LCSC `C5221752`，0° 正常焊接引脚定义）+ 谐振调谐/储能电容 + LED 发光微电路**，强制执行正反面 **NFC 天线电磁净空区覆铜率 = 0%**（防止涡流屏蔽），生成完整原理图网表、PCB 走线/过孔/封装、BOM/CPL 贴片文件，通过 DFM + ERC 双校验零致命错误。

## 一键复现步骤

```powershell
# 方式 A：运行案例 2 完整脚本
.venv\Scripts\python.exe examples\02_nfc_glow_badge\run_example.py

# 方式 B：通过 CopperMuse CLI 构建自定义 NFC 发光徽章
.venv\Scripts\coppermuse.exe build-nfc `
  --front examples\02_nfc_glow_badge\assets\badge_front.png `
  --back examples\02_nfc_glow_badge\assets\badge_back.png `
  --out outputs\02_nfc_glow_badge\FireflyNFCBadge `
  --name FireflyNFCBadge

# 检查生成的 .eprj3 工程结构、官方格式校验与真机 DRC + 彩印 Gerber 导出
.venv\Scripts\coppermuse.exe eprj3 inspect outputs\02_nfc_glow_badge\FireflyNFCBadge
.venv\Scripts\coppermuse.exe eprj3 validate outputs\02_nfc_glow_badge\FireflyNFCBadge
.venv\Scripts\coppermuse.exe eda-verify outputs\02_nfc_glow_badge\FireflyNFCBadge --export-gerber outputs\02_nfc_glow_badge\Gerber_FireflyNFCBadge.zip
```

## 预期产出物

* `outputs/02_nfc_glow_badge/FireflyNFCBadge/`
  * `sch/Schematic1/{Schematic1.ecfg,P1.esch2}` & `sch/netlist.json`（6 颗器件含 `ST25DV04KC-IE8S3` + `R2` 0Ω 射频调谐桥 + 5 条完整电气网络 `V_EH`、`NFC_LA`、`NFC_LB`、`LED_A`、`VSS`）
  * `pcb/PCB1.epcb2`（无自交 6 匝螺旋线圈、双过孔跳线桥、18 颗 IPC-7351 SMD `PAD`、强制 `REGION PROHIBIT` 电磁净空区及双面彩印 `OBJ`/沉金 `FILL` 图元，真机 DRC 0 违规）
  * `bom.csv` & `cpl.csv`（立创 SMT 标准 BOM 与坐标文件）
  * `dfm_report.json`（`keepout_copper_pct.nfc_antenna_keepout == 0.0`）与 `erc_report.json`（含 Wheeler 电感与 13.56 MHz 谐振频率计算）
  * `assets/preview_top.png`、`assets/preview_bottom.png`、`assets/inspection_sheet_*.png`
  * `../Gerber_FireflyNFCBadge.zip`（真机导出的嘉立创彩印 Gerber，含 `.FCTS`/`.FCBS`/`.FCBO`/`.GBP`/`.DRL`）

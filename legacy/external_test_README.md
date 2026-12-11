# external_test — 外部来源测试图

独立于 `plateData300`（CBLPRD LMDB）和 `Car.jpg` 的测试图，用于检验两个模型在**换数据源**后的表现。

## 目录结构

```
external_test/
├── scenes/          # 整车场景图 35 张：CCPD2019 官方 sample 28 张 + 新能源绿牌 3 张 + 生成样板 4 张
├── plates/          # 整牌裁剪图 13 张，ImageFolder 结构（blue 7 / green 4 / yellow 2），统一 240×80
├── manifest.json          # 场景图来源清单
├── plates_manifest.json   # 整牌图标注与裁剪框
├── ocr_results.json       # 字符识别批量测试结果
└── README.md
```

## 数据来源

| 来源 | 用途 | 图数 | 说明 |
|---|---|---:|---|
| `xiezhihua001/CCPD`（官方 sample） | 场景图 + 蓝牌裁剪 | 28 | ECCP2018 官方样例，含 blur/db/challenge/fn/rotate/tilt/np 各子集；真实停车场抓拍 |
| `Tombolibo/New-energy-vehicle-license-plate-detection-and-recognition-based-on-YOLOv5-and-PaddleOCR` | 绿牌场景图 | 3 | 真实新能源绿牌，含特写与远景 |
| `huangxinping/chinese_license_plates` | 黄/蓝/绿样板 | 6 | **合成理想样板**，非真实抓拍，只作颜色分类 sanity check |

CCPD 采用 MIT 许可；其余两个仓库未标注明确许可，仅作学习/研究用途。

## 已清理的废图

按"人眼无法识别出车牌"的标准删除 10 张：

| 文件 | 原因 |
|---|---|
| `ccpd_024.jpg`、`ccpd_025.jpg`、`ccpd_027.jpg` | CCPD-NP 子集，无牌车/车牌被完全遮挡，人眼找不到车牌 |
| `sample_03_湘NL89HY.jpg`、`sample_05_鲁ARAJ3U.jpg` | 白牌、黑牌样板，不在蓝/绿/黄三分类内 |
| `plates/blue/ccpd_010/014/018/022/026.png` | 早期裁剪框错误，把车身/整片蓝色区域当成车牌 |

保留了夜间、雨夜、失焦、倾斜等模糊但**人眼仍能辨认车牌**的图——这些是有价值的难例，删掉测试就失去意义。

## 测试一：车牌底色分类

```bash
cd src
python train_plate_color.py --predict external_test/plates
```

`--predict` 传入 ImageFolder 目录，逐张输出预测类别和置信度。真实标签见 `plates_manifest.json`。

结果（2026-12-10）：**13 张命中 12 张，准确率 92.3%**。

- 唯一误判：`ccpd_019.png`，蓝牌被判为绿（置信 0.9066）。该图蓝底受反光偏青，与 `README.md` 中记录的"极端条件下蓝绿混淆"弱点一致。
- 合成样板全部正确但置信度不说明问题（理想色块）。
- 蓝牌裁剪图的置信度普遍在 0.67–0.89，明显低于干净集的 1.0——换数据源后模型没那么笃定，这才是真实泛化水平。

## 测试二：字符识别（定位 + 分割 + 识别）

```bash
# 在仓库根目录运行
MPLBACKEND=Agg python src/test_external.py
# 或只跑前 10 张
MPLBACKEND=Agg python src/test_external.py src/external_test/scenes --limit 10
```

脚本复用 `getplate.py` 的定位/分割逻辑（算法未改），把单张流程改成批量，结果写入 `ocr_results.json`。

结果（2026-12-10，32 张场景图）：**7 张走完流程，但没有一张输出完整 7 位车牌号；25 张在定位或字符分割阶段就失败**。走通的 7 张也只吐出 1–4 个字符，例如 `ccpd_004.jpg` → `甘皖`、`ccpd_006.jpg` → `9鲁B6Z`。

这不是数据问题。原因在模型自身：

1. `find_card` 只用 `R≤30 且 B≥119` 的硬阈值找蓝牌。反光偏青、夜间偏蓝、带标注框的图直接定位失败。
2. `divide_each_character` 依赖白色像素列投影，字符粘连或模糊时切不出 7 个区。
3. `ModernCharNet` 用 `singledigit` 的固定 7 类目录顺序拼接结果，切少或切多都会错位。

绿色样板图天然无法定位（定位器只认蓝牌），这是预期行为，不是 bug。

## 局限

- 整牌图只有 13 张，黄牌仅 2 张且为合成样板，统计意义有限。
- 绿牌场景图只有 3 张，且其中 1 张是纯特写。
- 字符识别测试没有标注真值（CCPD sample 文件名不含车牌号），只能看流程是否跑通、输出是否合理，不能算准确率。

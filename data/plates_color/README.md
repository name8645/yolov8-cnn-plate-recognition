# plateData300 — 车牌底色识别练习集（300 张）

从开源中文车牌库中抽取、清洗、统一尺寸后的**整牌裁剪图**，用于车牌颜色/类型分类的练习。

## 目录结构

```
plateData300/
├── images/                 # 300 张平铺图，命名 <color>_<序号>.jpg
├── train/                  # ImageFolder 结构，可直接 dataset.ImageFolder(root)
│   ├── blue/  green/  yellow/
├── val/
│   ├── blue/  green/  yellow/
├── test/
│   ├── blue/  green/  yellow/
├── labels.csv              # 每张图的标注与元信息
├── stats.json              # 数量统计
└── README.md
```

`images/` 与 `train|val|test/` 是同一批图的两种组织方式，内容完全一致，任选一种用。

## 规模

| 划分 | 蓝 | 绿 | 黄 | 合计 |
|---|---:|---:|---:|---:|
| train | 94 | 75 | 41 | 210 |
| val | 21 | 15 | 10 | 46 |
| test | 20 | 15 | 9 | 44 |
| **合计** | **135** | **105** | **60** | **300** |

- 统一尺寸：**240 × 80**（3:1，接近标准车牌比例）
- 格式：JPEG，质量 92
- 类别：`blue`（普通蓝牌）、`green`（新能源渐变绿）、`yellow`（黄牌，含教练车/大型车）

## 数据来源

- 上游数据集：**CBLPRD（China-Balanced-License-Plate-Recognition-Dataset）** 的中文车牌 LMDB 版本
- 获取渠道：HuggingFace `richjjj/chinese_license_plate_rec` 的 `clpr_lmdb/val/data.mdb`
- 该 LMDB 含 3285 张已裁剪的真实车牌图，本项目从中筛选出 300 张

**许可提醒**：上游页面未标注明确许可证，LMDB 里也不含原始车牌号标签。本目录仅作**学习/研究用途**，商用前请自行核实上游许可。

## 处理流程

`src/tools/build_plate_dataset.py` 依次执行：

1. **解析 LMDB**：`src/tools/lmdb_extract.py` 直接按 LMDB 页结构读（不依赖 `lmdb` 库），抽出完整 JPEG
2. **解码校验**：丢弃无法解码的条目（75 条）
3. **尺寸过滤**：宽度 ≥ 70、高度 ≥ 22、宽高比 2.0–6.0（丢弃 57 + 131 条）
4. **底色判定**：排除白色字符后取高饱和像素的**色相直方图峰值**（OpenCV H，0–179）
   - 黄 `13–32` / 黄绿双拼 `33–45` / 绿 `46–99` / 蓝 `100–140`
   - 全库色相分布在 30–44 有明显空档，对应**大型新能源黄绿双拼号牌**，共 30 张，**整类剔除**（不属纯黄也不属纯绿）
5. **近重复去重**：dHash 汉明距离 ≤ 6 视为重复（去掉 15 张）
6. **按比例抽样**：蓝 45% / 绿 35% / 黄 20%，某色不足时由余量补足
7. **同源分组划分**：dHash 距离 ≤ 12 的图归为一组（同一块牌的多帧/多视角），**按组分配** train/val/test，并在每种底色内部各自分层
8. **统一缩放** 到 240×80，写 `labels.csv`

## labels.csv 字段

| 字段 | 说明 |
|---|---|
| `file` | 文件名，如 `blue_001.jpg` |
| `plate_color` | 底色标签：blue / green / yellow |
| `plate_no` | 车牌号，**本数据集为空**（上游未提供可对齐的标签） |
| `lmdb_key` | 在上游 LMDB 中的原始 key |
| `split` | train / val / test |
| `group` | 同源组编号，同组图不会跨集合 |
| `src_w` / `src_h` | 缩放前原始尺寸 |
| `color_score` | 底色判定的置信比例（色相峰值占比） |
| `sharpness` | 拉普拉斯方差，越大越清晰 |

## 质量校验结果

- 300 张全部可解码，尺寸统一 240×80
- `ImageFolder` 在三个划分下均能直接加载，类别数 3
- **跨集合完全重复图：0 张**
- **跨集合的分组：0 个**（282 个同源组，单组最多 2 张）
- 人工抽检 135 张（蓝 42 / 绿 42 / 黄 42）：蓝色标注无错；绿牌有极少数顶部过曝偏白；黄牌已剔除黄绿双拼，抽样中未发现错标

## 已知局限

1. **只有颜色标签，没有车牌号**。上游 LMDB 的 key 是 `image-000000001` 序号，配套的 `dataset_info.txt` 只给出车牌号的频次分布，无法与图片一一对应。因此本集适用于**车牌颜色/类型分类**或作为 CRNN/OCR 的输入图，不能直接训练字符识别。
2. **黄牌偏少（60 张）**。上游黄牌仅 326 张（占 11%），已按上限取满；且其中教练车（尾字"学"）占比较高。
3. **不含黄绿双拼、白牌、黑牌**。黄绿双拼 30 张已整类剔除，避免与黄/绿混淆。
4. **同源关系用 dHash 近似判断**，极端相似但角度差异大的同牌多帧可能未被归入同组。
5. 图源为裁剪后的车牌，**不含背景**，因此不能用于训练车牌检测（定位）模型。

## 用法示例

### 直接训练底色分类

```bash
cd src
python train_plate_color.py --epochs 40      # 训练 + val/test 评估，产物写入 plateData300/runs/
python eval_plate_color.py                   # 鲁棒性压力测试（失焦/欠曝/过曝/压缩/低分辨率/旋转/裁切）
python train_plate_color.py --predict plateData300/test/green
```

结果摘要：

- 干净测试集（44 张）准确率 **100%**，三类 F1 均为 1.0 —— 但底色任务本身太容易，这个数字不说明泛化能力
- 压力测试（300 张全量）：失焦、JPEG q=18、半分辨率、旋转 7°、四边裁 8% 掉点均 ≤1.7%
- 唯一弱项是**夜间欠曝 ×0.45**，准确率 88.3%（蓝 88.9% / 绿 81.0% / 黄 100%）
- 详细数据见 `runs/report.md` 与 `runs/stress.md`

### 作为通用 ImageFolder 数据源

```python
import os
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

root = "src/plateData300"
tf = transforms.Compose([
    transforms.Resize((80, 240)),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3),
])

train_ds = ImageFolder(os.path.join(root, "train"), transform=tf)
val_ds = ImageFolder(os.path.join(root, "val"), transform=tf)
test_ds = ImageFolder(os.path.join(root, "test"), transform=tf)

print(train_ds.classes)          # ['blue', 'green', 'yellow']
print(len(train_ds), len(val_ds), len(test_ds))   # 210 46 44

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
```

## 重新生成

```bash
cd src
python tools/build_plate_dataset.py <path/to/val_data.mdb> --target 300 --out plateData300
```

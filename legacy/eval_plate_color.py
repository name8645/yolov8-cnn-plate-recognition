# -*- coding: utf-8 -*-
"""
车牌底色分类 — 鲁棒性压力测试

为什么需要这个脚本：
    在 plateData300 干净测试集上准确率直接 100%。这不是模型强，而是"底色"这件事
    在裁剪良好的图上几乎线性可分——换个色相直方图阈值也能做到 95%+。
    100% 说明不了泛化能力，只说明数据集太干净。

    真实的退化来自：手机拍摄失焦、夜间欠曝、逆光过曝、微信压缩、远景低分辨率、
    车牌没裁正。本脚本把这些退化逐个施加到 300 张图上，看准确率怎么掉。

用法：
    python eval_plate_color.py                    # 全部退化，用 300 张图
    python eval_plate_color.py --sample 100       # 只抽 100 张，快一点
"""
import argparse
import io
import os
from collections import Counter

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset

from train_plate_color import (CLASSES, DATA_ROOT, IMG_H, IMG_W, MEAN, RUN_DIR, STD,
                               PlateColorNet)


def to_tensor(img: Image.Image) -> torch.Tensor:
    """PIL RGB -> 0~1 张量 (3, 80, 240)。

    注意：这里**只做缩放，不做标准化**。亮度归一化与 ImageNet 标准化都在
    PlateColorNet 内部完成，外面再标准化一次会让输入分布完全错位。
    """
    arr = np.asarray(img.resize((IMG_W, IMG_H), Image.BILINEAR), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


# ---------------- 退化算子 ----------------
def d_blur(img, radius=1.2):
    """失焦/轻微手抖"""
    return img.filter(ImageFilter.GaussianBlur(radius))


def d_blur_heavy(img, radius=2.5):
    """明显失焦，远景监控常见"""
    return img.filter(ImageFilter.GaussianBlur(radius))


def d_dark(img, factor=0.45):
    """夜间欠曝"""
    arr = np.asarray(img, dtype=np.float32) * factor
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def d_bright(img, factor=1.7):
    """逆光/过曝，新能源绿牌顶部最容易过曝成白"""
    arr = np.asarray(img, dtype=np.float32) * factor
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def d_jpeg(img, quality=18):
    """微信/朋友圈二次压缩"""
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def d_lowres(img, scale=0.5):
    """远景低分辨率后再插值放大"""
    w, h = img.size
    small = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)
    return small.resize((w, h), Image.BILINEAR)


def d_crop(img, ratio=0.08):
    """车牌没裁正，四周各切掉 8%"""
    w, h = img.size
    dx, dy = int(w * ratio), int(h * ratio)
    return img.crop((dx, dy, w - dx, h - dy))


def d_rotate(img, deg=7):
    """车身倾斜，车牌整体旋转"""
    return img.rotate(deg, resample=Image.BILINEAR, expand=False, fillcolor=(128, 128, 128))


def d_combo(img):
    """夜间 + 压缩 + 失焦三重叠加，最接近真实难样本"""
    return d_jpeg(d_blur(d_dark(img, 0.55), 1.5), quality=25)


DEGRADATIONS = [
    ("clean", "干净原图", lambda im: im),
    ("blur_1.2", "轻微失焦 σ=1.2", d_blur),
    ("blur_2.5", "明显失焦 σ=2.5", d_blur_heavy),
    ("dark_0.45", "夜间欠曝 ×0.45", d_dark),
    ("bright_1.7", "过曝 ×1.7", d_bright),
    ("jpeg_q18", "JPEG 压缩 q=18", d_jpeg),
    ("lowres_0.5", "半分辨率再放大", d_lowres),
    ("crop_8%", "四边裁掉 8%", d_crop),
    ("rotate_7°", "旋转 7 度", d_rotate),
    ("combo", "欠曝+模糊+压缩", d_combo),
]


# ---------------- 数据集 ----------------
class StressSet(Dataset):
    """对每张图施加同一种退化，返回张量与真实标签"""

    def __init__(self, items, op):
        self.items = items      # [(path, label_index), ...]
        self.op = op

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y = self.items[i]
        img = Image.open(path).convert("RGB")
        return to_tensor(self.op(img)), y


def load_items(sample=None, seed=42):
    """从 images/ + labels.csv 读全部 300 张（样本比 test 的 44 张更稳定）"""
    import csv
    label_map = {c: i for i, c in enumerate(CLASSES)}
    items = []
    with open(os.path.join(DATA_ROOT, "labels.csv"), encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            p = os.path.join(DATA_ROOT, "images", row["file"])
            if os.path.exists(p):
                items.append((p, label_map[row["plate_color"]], row["sharpness"]))
    items.sort(key=lambda x: x[0])
    if sample and sample < len(items):
        rng = np.random.RandomState(seed)
        idx = rng.choice(len(items), sample, replace=False)
        items = [items[i] for i in sorted(idx)]
    return items


@torch.no_grad()
def run(net, items, op, device, batch=32):
    net.eval()
    loader = DataLoader(StressSet([(p, y) for p, y, _ in items], op), batch_size=batch)
    ys, ps = [], []
    for X, y in loader:
        ps.extend(net(X.to(device)).argmax(1).cpu().tolist())
        ys.extend(y.tolist())
    ys, ps = np.array(ys), np.array(ps)
    acc = float((ys == ps).mean())
    recalls = {CLASSES[i]: (float((ps[ys == i] == i).mean()) if (ys == i).sum() else float("nan"))
               for i in range(len(CLASSES))}
    return acc, recalls, Counter(ys.tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=None, help="抽样数量，默认全部 300 张")
    ap.add_argument("--ckpt", type=str, default=os.path.join(RUN_DIR, "plate_color_net.pth"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = PlateColorNet(len(CLASSES)).to(device)
    net.load_state_dict(torch.load(args.ckpt, map_location=device))

    items = load_items(args.sample)
    print(f"device={device}  样本 {len(items)} 张  权重 {args.ckpt}\n")

    rows, base = [], None
    for key, name, op in DEGRADATIONS:
        acc, recalls, cnt = run(net, items, op, device)
        if base is None:
            base = acc
        rows.append((key, name, acc, acc - base, recalls, cnt))
        print(f"{name:<18} acc {acc:.4f}  drop {acc-base:+.4f}  "
              + "  ".join(f"{c} {(recalls[c]*100 if recalls[c]==recalls[c] else float('nan')):.1f}%"
                          for c in CLASSES))

    lines = ["# 车牌底色分类 — 鲁棒性压力测试", "",
             f"- 权重: `{os.path.relpath(args.ckpt, DATA_ROOT)}`",
             f"- 样本: {len(items)} 张（来自 labels.csv 全量，比 test 的 44 张更稳定）",
             f"- 各类样本数: " + ", ".join(f"{k} {v}" for k, v in rows[0][5].items()),
             "", "| 退化 | 条件 | 准确率 | 相对干净图 | 蓝召回 | 绿召回 | 黄召回 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for key, name, acc, drop, recalls, _ in rows:
        lines.append(f"| {key} | {name} | {acc:.4f} | {drop:+.4f} | "
                     + " | ".join(f"{recalls[c]:.4f}" for c in CLASSES) + " |")
    lines += ["", "注：单张退化是孤立压力，不代表真实分布的加权结果；`combo` 最接近夜拍难例。", ""]

    out = os.path.join(RUN_DIR, "stress.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n报告: {out}")


if __name__ == "__main__":
    main()

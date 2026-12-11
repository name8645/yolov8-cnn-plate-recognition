# -*- coding: utf-8 -*-
"""
车牌底色分类训练脚本（plateData300 专用）

任务：整牌裁剪图 -> 3 类底色（blue 蓝牌 / green 新能源绿牌 / yellow 黄牌）
数据：./plateData300/{train,val,test}/{blue,green,yellow}，统一 240x80

与原 main.py 的区别：
  1. 不再随机切分，直接用数据集里已经按同源组划分好的 train/val/test
     （同组的多帧不会跨集合，避免验证集泄漏）
  2. 输入是 3 通道彩色整牌图，不是 20x20 灰度单字
  3. 输出 3 类而不是 65 类
  4. 黄牌只有 40 余张，用类别权重补偿不平衡
  5. 评估给出每类 P/R/F1 与混淆矩阵，而不是只看总准确率

用法：
  python train_plate_color.py                 # 默认 40 epoch
  python train_plate_color.py --epochs 60
  python train_plate_color.py --predict ../src/plateData300/test/green   # 只做推理
"""
import argparse
import json
import os
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder

# ==================== 0. 路径与常量 ====================
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(os.path.dirname(HERE), "data", "plates_color")
RUN_DIR = os.path.join(DATA_ROOT, "runs")
CLASSES = ["blue", "green", "yellow"]          # ImageFolder 按字母序，blue<green<yellow
MEAN = [0.485, 0.456, 0.406]                   # 与 ImageNet 一致，便于以后换预训练骨干
STD = [0.229, 0.224, 0.225]
IMG_H, IMG_W = 80, 240


# ==================== 1. 数据增强 ====================
class RandomGamma:
    """随机 gamma 曝光扰动（PIL 级别，需放在 ToTensor 之前）。

    为什么必须加：压力测试显示，把图整体压暗到 ×0.45 后，绿牌召回从 99% 崩到 5.7%。
    原因是绿牌（渐变绿）在暗光下色相往蓝绿偏移，模型学到的是"亮绿=绿"，一暗就判蓝。
    ColorJitter 的 brightness 是线性缩放，覆盖不到夜拍的效果；gamma 能改变中间调的非线性分布，
    和欠曝更接近，因此补这一项。
    """

    def __init__(self, p=0.4, gamma_range=(0.45, 1.8)):
        self.p = p
        self.gamma_range = gamma_range

    def __call__(self, img):
        if np.random.rand() > self.p:
            return img
        gamma = np.random.uniform(*self.gamma_range)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = np.clip(arr ** gamma, 0.0, 1.0) * 255.0
        return Image.fromarray(arr.astype(np.uint8))


def build_transforms():
    """训练用强增强 / 验证与测试只做确定性缩放。

    色相抖动刻意压到 0.03（约 ±5.4 度）：绿牌和绿黄双拼、黄牌的色相差很小，
    一旦放开色相抖动，模型会学到"颜色偏了也能算对"，反而伤害泛化。
    亮度扰动则要放得足够大（±0.4），配合 RandomGamma 覆盖夜拍场景。
    """
    train_tf = transforms.Compose([
        # 按 3:1 比例做随机裁剪，保留车牌形状，最小覆盖 75% 面积
        transforms.RandomResizedCrop((IMG_H, IMG_W), scale=(0.75, 1.0), ratio=(2.4, 3.6)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(3, fill=128),
        transforms.ColorJitter(brightness=0.4, contrast=0.25, saturation=0.2, hue=0.03),
        RandomGamma(p=0.4, gamma_range=(0.45, 1.8)),
        transforms.ToTensor(),      # 只到 0~1，标准化在 PlateColorNet 内部做
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_H, IMG_W)),
        transforms.ToTensor(),
    ])
    return train_tf, eval_tf


# ==================== 2. 模型 ====================
class LumNorm(nn.Module):
    """逐图亮度归一化：x / mean(x)，只除以三通道均值，不改动通道间比例。

    为什么加：压力测试显示夜间欠曝 ×0.45 时绿牌召回从 99% 掉到 5.7%。
    查下来不是数据问题——模型学到的是"绿牌亮、蓝牌暗"这种亮度捷径。
    ×0.45 是纯全局缩放，色相不变，但亮度变了，捷径立刻失效。

    这层把每张图的平均亮度归一化到 1，全局缩放对网络完全透明，
    同时因为是三通道同除一个标量，色相与饱和度信息完整保留（不像 InstanceNorm
    那样逐通道标准化，会把颜色关系一起抹掉）。
    """

    def forward(self, x):
        m = x.mean(dim=1, keepdim=True).clamp(min=1e-4)
        return x / m


class PlateColorNet(nn.Module):
    """轻量卷积网络：逐图亮度归一化 + 5 个 stride-2 卷积块 + 全局平均池化。

    输入 (3, 80, 240)，逐层下采样 80x240 -> 40x120 -> 20x60 -> 10x30 -> 5x15 -> 3x8，
    最后自适应平均池化到 1x1。参数量约 0.76M，210 张训练图足够，不会一上来就过拟合。
    """

    def __init__(self, num_classes=3, lum_norm=True,
                 mean=MEAN, std=STD):
        super().__init__()
        # ⚠️ 标准化必须放在 LumNorm 之后。先用均值为 0 的标准化张量做亮度归一化，
        #   三通道均值可能接近 0 或为负，一除就把颜色关系翻掉
        #   （实测把 7/93 张蓝牌稳定判成绿牌）。
        self.register_buffer('mean', torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(std).view(1, 3, 1, 1))

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            )

        self.norm = LumNorm() if lum_norm else nn.Identity()
        self.features = nn.Sequential(
            block(3, 32),      # -> 32 x 40 x 120
            block(32, 64),     # -> 64 x 20 x 60
            block(64, 128),    # -> 128 x 10 x 30
            block(128, 192),   # -> 192 x 5 x 15
            block(192, 256),   # -> 256 x 3 x 8
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.norm(x)                        # 在 0~1 原始尺度上去掉亮度自由度
        x = (x - self.mean) / self.std           # 再按 ImageNet 统计标准化
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


# ==================== 3. 数据加载 ====================
def build_loaders(batch_size=32, num_workers=0):
    train_tf, eval_tf = build_transforms()
    sets = {}
    for split, tf, shuffle in (("train", train_tf, True),
                               ("val", eval_tf, False),
                               ("test", eval_tf, False)):
        root = os.path.join(DATA_ROOT, split)
        if not os.path.isdir(root):
            raise FileNotFoundError(f"缺少数据目录: {root}")
        ds = ImageFolder(root, transform=tf)
        if ds.classes != CLASSES:
            raise ValueError(f"{split} 类别顺序异常: {ds.classes}，应为 {CLASSES}")
        sets[split] = ds
        loader = DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                            num_workers=num_workers, pin_memory=torch.cuda.is_available())
        sets[split + "_loader"] = loader
    return sets


def class_weights(ds):
    """按频率的倒数给权重，黄牌少就权重大，避免模型躺平全猜蓝牌。"""
    counts = Counter(ds.targets)
    total = len(ds.targets)
    w = [total / (len(CLASSES) * counts[i]) for i in range(len(CLASSES))]
    return torch.tensor(w, dtype=torch.float32), counts


# ==================== 4. 评估 ====================
@torch.no_grad()
def collect_preds(net, loader, device):
    net.eval()
    ys, ps, probs = [], [], []
    for X, y in loader:
        out = net(X.to(device))
        p = out.softmax(dim=1)
        ps.extend(p.argmax(dim=1).cpu().tolist())
        probs.extend(p.max(dim=1).values.cpu().tolist())
        ys.extend(y.tolist())
    net.train()
    return ys, ps, probs


def metrics(ys, ps):
    n = len(ys)
    acc = sum(int(a == b) for a, b in zip(ys, ps)) / n
    cm = [[0] * len(CLASSES) for _ in CLASSES]
    for a, b in zip(ys, ps):
        cm[a][b] += 1

    per_class = []
    for i, name in enumerate(CLASSES):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(len(CLASSES)) if r != i)
        fn = sum(cm[i][c] for c in range(len(CLASSES)) if c != i)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class.append({"class": name, "support": tp + fn, "precision": prec,
                          "recall": rec, "f1": f1})
    macro_f1 = sum(c["f1"] for c in per_class) / len(per_class)
    return {"accuracy": acc, "macro_f1": macro_f1, "per_class": per_class,
            "confusion_matrix": cm, "num_samples": n}


def format_report(m, title):
    lines = [f"## {title}", "",
             f"- 样本数 {m['num_samples']}，准确率 {m['accuracy']:.4f}，宏平均 F1 {m['macro_f1']:.4f}",
             "",
             "| 类别 | 样本 | 精确率 | 召回率 | F1 |",
             "|---|---:|---:|---:|---:|"]
    for c in m["per_class"]:
        lines.append(f"| {c['class']} | {c['support']} | {c['precision']:.4f} | "
                     f"{c['recall']:.4f} | {c['f1']:.4f} |")
    lines += ["", "混淆矩阵（行=真实，列=预测）：", "",
              "| 真实\\预测 | " + " | ".join(CLASSES) + " |",
              "|---|" + "---:|" * len(CLASSES)]
    for i, name in enumerate(CLASSES):
        lines.append(f"| {name} | " + " | ".join(str(v) for v in m["confusion_matrix"][i]) + " |")
    return "\n".join(lines)


# ==================== 5. 训练 ====================
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    sets = build_loaders(args.batch_size, args.workers)
    tr, va, te = sets["train"], sets["val"], sets["test"]
    print(f"device={device}  train={len(tr)}  val={len(va)}  test={len(te)}")

    cw, counts = class_weights(tr)
    print("训练集类别分布: " + ", ".join(f"{CLASSES[i]}={counts[i]}" for i in range(len(CLASSES))))
    print("类别权重: " + ", ".join(f"{CLASSES[i]}={cw[i]:.3f}" for i in range(len(CLASSES))))

    net = PlateColorNet(num_classes=len(CLASSES)).to(device)
    n_param = sum(p.numel() for p in net.parameters())
    print(f"参数量 {n_param/1e6:.3f}M")

    loss_fn = nn.CrossEntropyLoss(weight=cw.to(device), label_smoothing=args.label_smoothing)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    os.makedirs(RUN_DIR, exist_ok=True)
    ckpt = os.path.join(RUN_DIR, "plate_color_net.pth")
    best_f1, best_state, history = -1.0, None, []

    for epoch in range(1, args.epochs + 1):
        net.train()
        t0 = time.time()
        loss_sum, correct, seen = 0.0, 0, 0
        for X, y in sets["train_loader"]:
            X, y = X.to(device), y.to(device)
            out = net(X)
            loss = loss_fn(out, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()
            seen += y.size(0)
        sched.step()

        ys, ps, _ = collect_preds(net, sets["val_loader"], device)
        m = metrics(ys, ps)
        history.append({"epoch": epoch, "train_loss": loss_sum / seen,
                        "train_acc": correct / seen, "val_acc": m["accuracy"],
                        "val_macro_f1": m["macro_f1"]})

        flag = ""
        if m["macro_f1"] > best_f1:
            best_f1 = m["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            flag = "  *best"
        print(f"epoch {epoch:3d}/{args.epochs}  loss {loss_sum/seen:.4f}  "
              f"train {correct/seen:.4f}  val {m['accuracy']:.4f}  "
              f"valF1 {m['macro_f1']:.4f}  {time.time()-t0:.1f}s{flag}")

    if best_state is not None:
        net.load_state_dict(best_state)
    torch.save(net.state_dict(), ckpt)
    print(f"\n最佳验证宏F1 {best_f1:.4f}，权重已保存: {ckpt}")

    # 验证集 / 测试集最终报告
    val_ys, val_ps, _ = collect_preds(net, sets["val_loader"], device)
    val_m = metrics(val_ys, val_ps)
    test_ys, test_ps, test_probs = collect_preds(net, sets["test_loader"], device)
    test_m = metrics(test_ys, test_ps)

    report = ["# 车牌底色分类 — 训练结果", "",
              f"- 设备 `{device}`，epoch {args.epochs}，batch {args.batch_size}，lr {args.lr}",
              f"- 数据: train {len(tr)} / val {len(va)} / test {len(te)}（同源组划分，无跨集合泄漏）",
              f"- 类别权重: " + ", ".join(f"{CLASSES[i]} {cw[i]:.3f}" for i in range(len(CLASSES))),
              "", format_report(val_m, "验证集"), "", format_report(test_m, "测试集"), ""]

    # 附带列出测试集里置信度最低的样本，方便人工复核
    paths = [p for p, _ in te.samples]
    order = sorted(range(len(test_probs)), key=lambda i: test_probs[i])[:5]
    report += ["## 测试集中置信度最低的 5 张", "", "| 文件 | 真实 | 预测 | 置信度 |", "|---|---|---|---|"]
    for i in order:
        report.append(f"| {os.path.basename(paths[i])} | {CLASSES[test_ys[i]]} | "
                      f"{CLASSES[test_ps[i]]} | {test_probs[i]:.3f} |")

    rpt_path = os.path.join(RUN_DIR, "report.md")
    with open(rpt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")
    with open(os.path.join(RUN_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"val": val_m, "test": test_m, "history": history,
                   "class_counts": {CLASSES[i]: counts[i] for i in range(len(CLASSES))}},
                  f, ensure_ascii=False, indent=2)

    print("\n" + format_report(test_m, "测试集"))
    print(f"\n报告: {rpt_path}")
    return net, ckpt, test_m


# ==================== 6. 单图/目录推理 ====================
def predict(net, path, device):
    """支持三种输入：单张图片、按类别分子文件夹的目录、平铺图片目录。"""
    tf = build_transforms()[1]

    if os.path.isfile(path):
        img = tf(Image.open(path).convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            p = net(img.to(device)).softmax(1)[0]
        return {"file": os.path.basename(path),
                "pred": CLASSES[int(p.argmax())],
                "probs": {CLASSES[i]: round(float(p[i]), 4) for i in range(len(CLASSES))}}

    if not os.path.isdir(path):
        raise FileNotFoundError(f"路径不存在: {path}")

    files = sorted(f for f in os.listdir(path)
                   if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))
    if not files:      # 没有平铺图，就当成 ImageFolder（内含 blue/green/yellow 子目录）
        ds = ImageFolder(path, transform=tf)
        loader = DataLoader(ds, batch_size=32)
        ys, ps, probs = collect_preds(net, loader, device)
        paths = [p for p, _ in ds.samples]
    else:
        imgs = torch.stack([tf(Image.open(os.path.join(path, f)).convert("RGB")) for f in files])
        with torch.no_grad():
            p = net(imgs.to(device)).softmax(1)
        ps = p.argmax(1).cpu().tolist()
        probs = p.max(1).values.cpu().tolist()
        paths = [os.path.join(path, f) for f in files]

    out = [{"file": os.path.basename(p), "pred": CLASSES[q], "conf": round(c, 4)}
           for p, q, c in zip(paths, ps, probs)]
    hits = [o for o in out if o["pred"] == os.path.basename(path).lower()]
    if os.path.basename(path).lower() in CLASSES:
        print(f"目录名 {os.path.basename(path)} 被当作真实标签：命中 {len(hits)}/{len(out)}")
    return out


# ==================== 7. 入口 ====================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=0)   # Windows 下多进程易出问题，默认 0
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--predict", type=str, default=None, help="给定图片或目录，只做推理")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.predict:
        ckpt = os.path.join(RUN_DIR, "plate_color_net.pth")
        if not os.path.exists(ckpt):
            raise FileNotFoundError(f"未找到权重 {ckpt}，请先训练")
        net = PlateColorNet(len(CLASSES)).to(device)
        net.load_state_dict(torch.load(ckpt, map_location=device))
        net.eval()
        print(json.dumps(predict(net, args.predict, device), ensure_ascii=False, indent=2))
        return

    train(args)


if __name__ == "__main__":
    main()

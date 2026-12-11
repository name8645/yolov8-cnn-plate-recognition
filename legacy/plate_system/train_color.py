# -*- coding: utf-8 -*-
"""训练底色分类器，产物写入 weights/color_net.pth。

数据来自 ../src/plateData300，train/val/test 是预先按同源组划好的，
同组多帧不跨集合，不存在验证集泄漏。

用法：
    python train_color.py
    python train_color.py --epochs 60
"""
import argparse
import json
import os
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder

from config import (COLOR_BATCH, COLOR_CLASSES, COLOR_DATA, COLOR_CKPT,
                    COLOR_EPOCHS, COLOR_LR, WEIGHTS)
from nets import PlateColorNet


class RandomGamma:
    """随机 gamma 曝光扰动。夜拍欠曝下绿牌会被判成蓝牌，全靠这一项和 LumNorm 兜住。"""

    def __init__(self, p=0.4, gamma_range=(0.45, 1.8)):
        self.p = p
        self.gamma_range = gamma_range

    def __call__(self, img):
        if np.random.rand() > self.p:
            return img
        gamma = np.random.uniform(*self.gamma_range)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return transforms.functional.to_pil_image(np.clip(arr ** gamma, 0, 1).astype(np.float32))


def build_transforms():
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop((80, 240), scale=(0.75, 1.0), ratio=(2.4, 3.6)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(3, fill=128),
        transforms.ColorJitter(brightness=0.4, contrast=0.25, saturation=0.2, hue=0.03),
        RandomGamma(p=0.4, gamma_range=(0.45, 1.8)),
        transforms.ToTensor(),      # 只到 0~1，标准化在 PlateColorNet 内部做
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((80, 240)),
        transforms.ToTensor(),
    ])
    return train_tf, eval_tf


def load_split(split, tf, batch_size, shuffle):
    root = os.path.join(COLOR_DATA, split)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"缺少数据目录 {root}，请确认 ../src/plateData300 存在")
    ds = ImageFolder(root, transform=tf)
    if ds.classes != COLOR_CLASSES:
        raise ValueError(f"{split} 类别顺序异常 {ds.classes}，应为 {COLOR_CLASSES}")
    return ds, DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                          num_workers=0, pin_memory=torch.cuda.is_available())


@torch.no_grad()
def predict_all(net, loader, device):
    net.eval()
    ys, ps = [], []
    for X, y in loader:
        ps.extend(net(X.to(device)).argmax(1).cpu().tolist())
        ys.extend(y.tolist())
    net.train()
    return ys, ps


def scores(ys, ps):
    n = len(ys)
    acc = sum(int(a == b) for a, b in zip(ys, ps)) / n
    cm = [[0] * 3 for _ in range(3)]
    for a, b in zip(ys, ps):
        cm[a][b] += 1
    per = []
    for i, name in enumerate(COLOR_CLASSES):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(3) if r != i)
        fn = sum(cm[i][c] for c in range(3) if c != i)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per.append({'class': name, 'support': tp + fn, 'precision': prec,
                    'recall': rec, 'f1': f1})
    return {'accuracy': acc, 'macro_f1': sum(p['f1'] for p in per) / 3,
            'per_class': per, 'confusion': cm, 'n': n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=COLOR_EPOCHS)
    ap.add_argument('--batch-size', type=int, default=COLOR_BATCH)
    ap.add_argument('--lr', type=float, default=COLOR_LR)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)

    train_tf, eval_tf = build_transforms()
    tr, tr_loader = load_split('train', train_tf, args.batch_size, True)
    va, va_loader = load_split('val', eval_tf, args.batch_size, False)
    te, te_loader = load_split('test', eval_tf, args.batch_size, False)
    print(f'device={device}  train={len(tr)} val={len(va)} test={len(te)}')

    counts = Counter(tr.targets)
    cw = torch.tensor([len(tr.targets) / (3 * counts[i]) for i in range(3)], dtype=torch.float32)
    print('类别权重 ' + ', '.join(f'{COLOR_CLASSES[i]}={cw[i]:.3f}' for i in range(3)))

    net = PlateColorNet(3).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=cw.to(device), label_smoothing=0.1)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_f1, best_state = -1.0, None
    for ep in range(1, args.epochs + 1):
        net.train()
        t0, loss_sum, correct, seen = time.time(), 0.0, 0, 0
        for X, y in tr_loader:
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

        m = scores(*predict_all(net, va_loader, device))
        flag = ''
        if m['macro_f1'] > best_f1:
            best_f1 = m['macro_f1']
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            flag = '  *best'
        print(f"epoch {ep:3d}/{args.epochs}  loss {loss_sum/seen:.4f}  "
              f"train {correct/seen:.4f}  val {m['accuracy']:.4f}  "
              f"valF1 {m['macro_f1']:.4f}  {time.time()-t0:.1f}s{flag}")

    net.load_state_dict(best_state)
    os.makedirs(WEIGHTS, exist_ok=True)
    torch.save(net.state_dict(), COLOR_CKPT)

    test_m = scores(*predict_all(net, te_loader, device))
    print(f"\n测试集: acc {test_m['accuracy']:.4f}  macroF1 {test_m['macro_f1']:.4f}")
    for c in test_m['per_class']:
        print(f"  {c['class']:<6} n={c['support']:<3} P={c['precision']:.3f} "
              f"R={c['recall']:.3f} F1={c['f1']:.3f}")
    print(f"\n权重已保存: {COLOR_CKPT}")

    with open(os.path.join(WEIGHTS, 'color_metrics.json'), 'w', encoding='utf-8') as f:
        json.dump({'val_best_macro_f1': best_f1, 'test': test_m,
                   'epochs': args.epochs}, f, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()

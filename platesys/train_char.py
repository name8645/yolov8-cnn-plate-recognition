# -*- coding: utf-8 -*-
"""训练字符识别器（65 类：0-9 / A-Z 去 I,O / 31 个省份简称）。

数据：data/character，16222 张 20x20 灰度图。

这次的改动是**加数据增强**，不是改网络。
原因：训练集是干净裁剪的 20x20 单字，而推理时输入来自顶帽/黑帽二值化后的字符，
笔画粗细、边缘锯齿、轻微位移都和训练集有分布差。网络没变（ModernCharNet 与旧版
完全一致，旧权重可直接加载），只把"干净→二值化"这个 gap 用增强补上：
    * RandomAffine     —— 分割框的位移/缩放/轻微倾斜
    * MinFilter/MaxFilter —— 模拟二值化后笔画变粗/变细
    * GaussianBlur     —— 模拟失焦与压缩
    * RandomErasing    —— 模拟边框残留、铆钉遮挡

用法：
    python -m platesys.train_char
    python -m platesys.train_char --epochs 20
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import ImageFilter
from torch.utils.data import DataLoader, SubsetRandomSampler
from torchvision import transforms
from torchvision.datasets import ImageFolder

from .config import (CHAR_BATCH, CHAR_CKPT, CHAR_DATA, CHAR_EPOCHS, CHAR_LR,
                     RUNS, WEIGHTS)
from .models import CHAR_MAP, ModernCharNet


class RandomMorph:
    """随机膨胀/腐蚀，模拟二值化后笔画粗细变化。"""

    def __init__(self, p=0.15, size=3):
        self.p, self.size = p, size

    def __call__(self, img):
        r = np.random.rand()
        if r > self.p:
            return img
        f = ImageFilter.MaxFilter(self.size) if r < self.p / 2 else ImageFilter.MinFilter(self.size)
        return img.filter(f)


def build_transforms():
    train_tf = transforms.Compose([
        transforms.Grayscale(),
        transforms.RandomAffine(degrees=4, translate=(0.06, 0.06),
                                scale=(0.88, 1.12), shear=3, fill=0),
        RandomMorph(p=0.15),
        transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 0.9))], p=0.25),
        transforms.ToTensor(),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.06), value=0.0),
    ])
    eval_tf = transforms.Compose([transforms.Grayscale(), transforms.ToTensor()])
    return train_tf, eval_tf


def main(argv=None):
    ap = argparse.ArgumentParser(description='训练字符识别器')
    ap.add_argument('--epochs', type=int, default=CHAR_EPOCHS)
    ap.add_argument('--batch-size', type=int, default=CHAR_BATCH)
    ap.add_argument('--lr', type=float, default=CHAR_LR)
    ap.add_argument('--val-ratio', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args(argv)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if not os.path.isdir(CHAR_DATA):
        raise FileNotFoundError(f'缺少字符数据目录 {CHAR_DATA}')

    train_tf, eval_tf = build_transforms()
    ds_tr = ImageFolder(CHAR_DATA, transform=train_tf)
    ds_ev = ImageFolder(CHAR_DATA, transform=eval_tf)
    if len(ds_tr.classes) != len(CHAR_MAP):
        raise ValueError(f'类别数 {len(ds_tr.classes)} 与 CHAR_MAP 的 {len(CHAR_MAP)} 不一致')
    print(f'device={device}  样本 {len(ds_tr)}  类别 {len(ds_tr.classes)}')

    idx = np.arange(len(ds_tr))
    np.random.seed(args.seed)
    np.random.shuffle(idx)
    n_val = int(len(ds_tr) * args.val_ratio)
    val_idx, train_idx = idx[:n_val], idx[n_val:]

    train_loader = DataLoader(ds_tr, batch_size=args.batch_size,
                              sampler=SubsetRandomSampler(train_idx), num_workers=0,
                              pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(ds_ev, batch_size=args.batch_size,
                            sampler=SubsetRandomSampler(val_idx), num_workers=0,
                            pin_memory=torch.cuda.is_available())

    net = ModernCharNet(len(CHAR_MAP)).to(device)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    history, best_acc, best_state = [], 0.0, None
    for ep in range(1, args.epochs + 1):
        net.train()
        t0, loss_sum, correct, seen = time.time(), 0.0, 0, 0
        for X, y in train_loader:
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

        net.eval()
        v_correct = v_seen = 0
        with torch.no_grad():
            for X, y in val_loader:
                v_correct += (net(X.to(device)).argmax(1) == y.to(device)).sum().item()
                v_seen += y.size(0)
        v_acc = v_correct / max(1, v_seen)
        flag = ''
        # 存最优而不是最后一个：验证准确率在 cosine 退火末端仍会抖动，
        # 直接存末轮会把已经更好的权重覆盖掉（实测末轮比峰值低 0.4 个点）。
        if v_acc > best_acc:
            best_acc = v_acc
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            flag = '  *best'
        history.append({'epoch': ep, 'loss': round(loss_sum / seen, 4),
                        'train_acc': round(correct / seen, 4),
                        'val_acc': round(v_acc, 4)})
        print(f'epoch {ep:2d}/{args.epochs}  loss {loss_sum / seen:.4f}  '
              f'train {correct / seen:.4f}  val {v_acc:.4f}  {time.time() - t0:.1f}s{flag}')

    if best_state is not None:
        net.load_state_dict(best_state)
    os.makedirs(WEIGHTS, exist_ok=True)
    torch.save(net.state_dict(), CHAR_CKPT)
    print(f'\n最优验证准确率 {best_acc:.4f}')
    print(f'\n权重已保存: {CHAR_CKPT}')

    out = os.path.join(RUNS, 'char')
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump({'epochs': args.epochs, 'samples': len(ds_tr),
                   'classes': len(CHAR_MAP), 'best_val_acc': round(best_acc, 4),
                   'history': history}, f, ensure_ascii=False, indent=2)
    return best_acc


if __name__ == '__main__':
    main()

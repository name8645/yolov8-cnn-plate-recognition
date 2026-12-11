# -*- coding: utf-8 -*-
"""训练字符识别器，产物写入 weights/char_net.pth。

数据来自 ../src/characterData/data：65 类（0-9、A-Z 去掉 I/O、31 个省份简称），
共 16222 张 20x20 图。训练/验证按 9:1 随机划分，与 src/main.py 保持一致。

用法：
    python train_char.py
    python train_char.py --epochs 15
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, SubsetRandomSampler
from torchvision import transforms
from torchvision.datasets import ImageFolder

from config import CHAR_BATCH, CHAR_CKPT, CHAR_DATA, CHAR_EPOCHS, CHAR_LR, WEIGHTS
from nets import CHAR_MAP, ModernCharNet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=CHAR_EPOCHS)
    ap.add_argument('--batch-size', type=int, default=CHAR_BATCH)
    ap.add_argument('--lr', type=float, default=CHAR_LR)
    ap.add_argument('--val-ratio', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if not os.path.isdir(CHAR_DATA):
        raise FileNotFoundError(f"缺少字符数据目录 {CHAR_DATA}")

    tf = transforms.Compose([transforms.Grayscale(), transforms.ToTensor()])
    ds = ImageFolder(CHAR_DATA, transform=tf)
    if ds.classes.__len__() != len(CHAR_MAP):
        raise ValueError(f'类别数 {len(ds.classes)} 与 CHAR_MAP 的 {len(CHAR_MAP)} 不一致')
    print(f'device={device}  样本 {len(ds)}  类别 {len(ds.classes)}')

    idx = np.arange(len(ds))
    np.random.seed(args.seed)
    np.random.shuffle(idx)
    n_val = int(len(ds) * args.val_ratio)
    val_idx, train_idx = idx[:n_val], idx[n_val:]

    train_loader = DataLoader(ds, batch_size=args.batch_size,
                              sampler=SubsetRandomSampler(train_idx),
                              num_workers=0, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(ds, batch_size=args.batch_size,
                            sampler=SubsetRandomSampler(val_idx),
                            num_workers=0, pin_memory=torch.cuda.is_available())

    net = ModernCharNet(len(CHAR_MAP)).to(device)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-4)

    history = []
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

        net.eval()
        v_correct, v_seen = 0, 0
        with torch.no_grad():
            for X, y in val_loader:
                v_correct += (net(X.to(device)).argmax(1) == y.to(device)).sum().item()
                v_seen += y.size(0)
        net.train()

        acc, v_acc = correct / seen, v_correct / v_seen
        history.append({'epoch': ep, 'loss': loss_sum / seen, 'train_acc': acc, 'val_acc': v_acc})
        print(f'epoch {ep:2d}/{args.epochs}  loss {loss_sum/seen:.4f}  '
              f'train {acc:.4f}  val {v_acc:.4f}  {time.time()-t0:.1f}s')

    os.makedirs(WEIGHTS, exist_ok=True)
    torch.save(net.state_dict(), CHAR_CKPT)
    print(f'\n权重已保存: {CHAR_CKPT}')

    with open(os.path.join(WEIGHTS, 'char_metrics.json'), 'w', encoding='utf-8') as f:
        json.dump({'epochs': args.epochs, 'samples': len(ds), 'classes': len(CHAR_MAP),
                   'best_val_acc': max(h['val_acc'] for h in history),
                   'history': history}, f, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()

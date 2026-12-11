# -*- coding: utf-8 -*-
"""量化评估：底色准确率 + 字符位数符合率。

plateData300 只有底色标签、没有车牌号标注，所以能定量评估的只有两件事：
    1. 底色分类对不对
    2. 切出来的字符数是否等于该底色的位数先验（蓝黄 7、绿 8）
字符识别本身只能用仓库自带的 Car.jpg（真值 苏E05EV8）做单点验证，或者人工看。

用法：
    python evaluate.py                    # 默认抽样 100 张
    python evaluate.py --sample 300       # 全量
"""
import argparse
import csv
import glob
import os
import random

import torch

from config import CHAR_CKPT, COLOR_CKPT, COLOR_DATA, EXPECTED_LEN
from pipeline import load_char_net, load_color_net, run_image

CAR_IMAGE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         'src', 'Car.jpg')
CAR_TRUTH = '苏E05EV8'


def load_sharpness():
    """labels.csv 里有构建数据集时算好的拉普拉斯方差，用来做质量分层。"""
    path = os.path.join(COLOR_DATA, 'labels.csv')
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path, encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            try:
                out[row['file']] = float(row['sharpness'])
            except (KeyError, ValueError):
                pass
    return out


def bucket_report(rows, key, edges=(0, 14000, 20000, 1e9)):
    """按质量分桶统计，看指标是不是被低质量图拖下来的。"""
    labels = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        labels.append(f'{int(lo)}-{int(hi) if hi < 1e8 else "inf"}')
    stats = {k: [0, 0, 0] for k in labels}

    for name, sharp, c_ok, n_ok in rows:
        if sharp is None:
            continue
        idx = len(edges) - 2
        for i in range(len(edges) - 1):
            if edges[i] <= sharp < edges[i + 1]:
                idx = i
                break
        st = stats[labels[idx]]
        st[0] += 1
        st[1] += c_ok
        st[2] += n_ok

    print(f'  按 {key} 分层：')
    print('    区间              样本   底色     位数')
    for k in labels:
        tot, c, nn = stats[k]
        if tot == 0:
            continue
        print(f'    {k:<16} {tot:<6} {c/tot:.3f}   {nn/tot:.3f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sample', type=int, default=100)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    color_net = load_color_net(COLOR_CKPT, device)
    char_net = load_char_net(CHAR_CKPT, device)

    # --- 1. 单点真值验证 ---
    print('== Car.jpg 单点验证 ==')
    r = run_image(CAR_IMAGE, color_net, char_net, device)
    ok = r['plate_no'] == CAR_TRUTH
    print(f"  真值 {CAR_TRUTH}  预测 {r['plate_no']}  底色 {r['color']}  "
          f"{'✓ 正确' if ok else '✗ 错误'}")
    print()

    # --- 2. plateData300 批量评估 ---
    sharp_map = load_sharpness()
    files = sorted(glob.glob(os.path.join(COLOR_DATA, 'images', '*.jpg')))
    random.Random(args.seed).shuffle(files)
    files = files[:args.sample]

    n = len(files)
    color_ok = count_ok = both_ok = 0
    per_color = {}
    failures = []
    rows = []

    print(f'== plateData300 抽样 {n} 张 ==')
    for f in files:
        base = os.path.basename(f)
        gt = base.split('_')[0]
        r = run_image(f, color_net, char_net, device)
        c_ok = r['color'] == gt
        n_ok = r['n_chars'] == r['expected_len']
        color_ok += c_ok
        count_ok += n_ok
        both_ok += (c_ok and n_ok)
        rows.append((base, sharp_map.get(base), c_ok, n_ok))

        st = per_color.setdefault(gt, [0, 0, 0])
        st[0] += 1
        st[1] += c_ok
        st[2] += n_ok

        if not c_ok and r['color']:
            failures.append((base, gt, r.get('color'), r['n_chars'], r['expected_len']))

    print(f'  底色准确率     {color_ok}/{n} = {color_ok/n:.3f}')
    print(f'  字符位数符合率 {count_ok}/{n} = {count_ok/n:.3f}')
    print(f'  两项都对       {both_ok}/{n} = {both_ok/n:.3f}')
    print()
    print('  分底色：')
    for c, (tot, co, no) in sorted(per_color.items()):
        print(f'    {c:<7} n={tot:<4} 底色 {co}/{tot}  位数 {no}/{tot}')
    print()
    bucket_report(rows, 'sharpness')
    if failures:
        print()
        print(f'  底色判错的样例（共 {len(failures)}）：')
        for name, gt, pred, got, exp in failures[:10]:
            print(f'    {name:<16} 真 {gt:<7} 判成 {pred:<7} 位数 {got}/{exp}')


if __name__ == '__main__':
    main()

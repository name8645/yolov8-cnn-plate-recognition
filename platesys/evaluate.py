# -*- coding: utf-8 -*-
"""统一评估：底色准确率 / 检测召回 / 端到端车牌号 / 耗时。

三块评估各自的真值来源，写清楚免得数字被误读：

1. **底色**：data/plates_color 的 test 划分（44 张，按同源组划分，无泄漏）。
   文件名前缀就是真值（blue_xxx.jpg）。这个数字会接近 1.0——底色在裁剪良好的
   整牌图上几乎线性可分，别当成本事。

2. **检测**：data/scenes 里 28 张 CCPD 场景图**自带黄色标注框**（数据源就是这样导出的）。
   这里把黄框当 GT，算 IoU≥0.5 的召回。注意这批图有标注框干扰，
   且只有 28 张，只能看量级，不能当 benchmark。

3. **端到端车牌号**：只有 5 张图有确定真值——data/demo/Car.jpg（苏E05EV8，真实照片）
   和 4 张样板图（文件名里带车牌号）。plateData300 没有车牌号标注，
   所以"字符识别准确率"在数据层面就**无法**定量评估，只能报位数符合率和单点结果。

用法：
    python -m platesys.evaluate --all
    python -m platesys.evaluate --color --sample 100
"""
import argparse
import glob
import json
import os
import re
import time

import cv2
import numpy as np
import torch

from .config import (COLOR_DATA, DEMO_IMAGE, EXPECTED_LEN, MANIFESTS, PLATES_EXT,
                     RUNS, SCENES)
from .detect import _iou
from .io_utils import imread
from .pipeline import PlatePipeline

# 文件名形如 sample_00_吉B2UCG挂.jpg —— 直接取车牌号
GT_NAME_RE = re.compile(r'sample_\d+_([\u4e00-\u9fa5][A-Z0-9\u4e00-\u9fa5]{5,7})')


# ==================== 1. 底色 ====================
def eval_color(pipe, sample=None):
    files = []
    for color in ('blue', 'green', 'yellow'):
        files += [(f, color) for f in sorted(
            glob.glob(os.path.join(COLOR_DATA, 'test', color, '*')))]
    if sample:
        files = files[:sample]

    ok = 0
    per = {}
    for f, gt in files:
        r = pipe.run(f)
        hit = (r.color == gt)
        ok += hit
        st = per.setdefault(gt, [0, 0])
        st[0] += 1
        st[1] += hit
    n = len(files)
    print(f'\n== 底色分类（test 划分 {n} 张）==')
    print(f'  准确率 {ok}/{n} = {ok / max(1, n):.4f}')
    for c, (t, h) in sorted(per.items()):
        print(f'    {c:<7} {h}/{t}')
    return {'n': n, 'accuracy': ok / max(1, n),
            'per_class': {c: {'n': t, 'ok': h} for c, (t, h) in per.items()}}


# ==================== 2. 检测 ====================
def _load_manifest_gt():
    """从 manifests 关联出真实场景图的**精确**车牌框。

    plates_manifest.json 记录了每张整牌裁剪图在原图中的 box 与原图 size；
    manifest.json 记录了场景图文件名与原始 source 的映射。两者按 source 关联，
    就能还原"scene 文件 -> 车牌框"。

    这比用黄框当 GT 可靠得多：黄框是数据源自带的标注矩形，边缘常和车牌本体
    差十几个像素，算出来的 IoU 系统性偏低。
    """
    try:
        with open(os.path.join(MANIFESTS, 'manifest.json'), encoding='utf-8') as f:
            man = json.load(f)
        with open(os.path.join(MANIFESTS, 'plates_manifest.json'), encoding='utf-8') as f:
            pm = json.load(f)
    except Exception:
        return {}
    src2file = {m['source']: m['file'] for m in man if m.get('source')}
    out = {}
    for p in pm:
        f = src2file.get(p.get('source'))
        if f and p.get('box'):
            out[f] = tuple(int(v) for v in p['box'])
    return out


def _yellow_gt(bgr):
    """CCPD 场景图里的黄色标注框 -> (x1,y1,x2,y2)。仅在没有精确标注时兜底。"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array((20, 120, 120)), np.array((35, 255, 255)))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    H, W = bgr.shape[:2]
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if w < 40 or h < 12:
            continue
        ar = w / max(1, h)
        if not (1.8 <= ar <= 6.5):
            continue
        if w * h < 0.002 * H * W:
            continue
        if best is None or w * h > best[2] * best[3]:
            best = (x, y, x + w, y + h)
    return best


def eval_detect(pipe):
    files = sorted(glob.glob(os.path.join(SCENES, '*.jpg')))
    gt_map = _load_manifest_gt()
    rows = []
    for f in files:
        bgr = imread(f)
        if bgr is None:
            continue
        name = os.path.basename(f)
        if name in gt_map:
            gt, gt_src = gt_map[name], 'manifest'
        else:
            gt, gt_src = _yellow_gt(bgr), 'yellow'
        dets = pipe.detector.detect(bgr)
        best_iou, best_src = 0.0, '-'
        if gt and dets:
            b = max(dets, key=lambda d: _iou(d.box, gt))
            best_iou, best_src = _iou(b.box, gt), b.source
        rows.append({'file': name, 'gt': list(gt) if gt else None, 'gt_src': gt_src,
                     'n_det': len(dets), 'best_iou': round(best_iou, 3),
                     'best_src': best_src, 'hit': best_iou >= 0.5})

    def _summ(tag, sub):
        valid = [r for r in sub if r['gt']]
        if not valid:
            return {}
        hits = sum(r['hit'] for r in valid)
        m = float(np.mean([r['best_iou'] for r in valid]))
        print(f'  [{tag}] {hits}/{len(valid)} 命中  mean IoU {m:.3f}')
        return {'n': len(valid), 'recall_at_0.5': hits / len(valid), 'mean_iou': m}

    print(f'\n== 检测（真实场景图 {len(rows)} 张，IoU≥0.5）==')
    res = {'n': len(rows),
           'precise': _summ('精确标注', [r for r in rows if r['gt_src'] == 'manifest']),
           'coarse': _summ('黄框近似', [r for r in rows if r['gt_src'] == 'yellow'])}
    miss = [r['file'] for r in rows if r['gt'] and not r['hit']]
    if miss:
        print(f'  未命中 {len(miss)} 张：' + ', '.join(miss[:8]))
    res['rows'] = rows
    return res


# ==================== 3. 端到端车牌号 ====================
# 号码"两行排版"的示意图：上排省份+字母、下排序号（如 sample_00 的"吉B" / "2UCG挂"）。
# 它们不是真实车牌照片，号码分两行印在牌面上，任何分割算法都无法正确读。
# 计入评估只会污染指标，所以在端到端评估里排除。
#
# 为什么用显式清单而不是自动判据：试过"宽高比 < 2.5"，被 240x80 的缩略版骗过
# （比例 3.0，和真实车牌一样）；试过"行投影找两个字符带"，sample_00 的上排
# 高度不到阈值，漏判。样本本来就是人工管理的，显式列出来更可靠、可审计。
NONSTANDARD = {'sample_00_吉B2UCG挂', 'sample_01_晋BBAHUD'}


def eval_gt(pipe):
    cases = []
    if os.path.exists(DEMO_IMAGE):
        cases.append((DEMO_IMAGE, '苏E05EV8', 'real_photo'))
    skipped = []
    for pat in ('sample_*.jpg', 'sample_*.png'):
        for f in list(glob.glob(os.path.join(SCENES, pat))) + \
                list(glob.glob(os.path.join(PLATES_EXT, '*', pat))):
            stem = os.path.splitext(os.path.basename(f))[0]
            m = GT_NAME_RE.search(os.path.basename(f))
            if not m:
                continue
            if stem in NONSTANDARD:
                skipped.append(os.path.basename(f))
                continue
            cases.append((f, m.group(1), 'plate_crop'))

    exact = 0
    rows = []
    for f, gt, kind in cases:
        r = pipe.run(f)
        hit = (r.plate_no == gt)
        exact += hit
        rows.append({'file': os.path.basename(f), 'gt': gt, 'pred': r.plate_no,
                     'color': r.color, 'ok': hit, 'kind': kind,
                     'ms': round(r.elapsed_ms, 1)})
        print(f"  {os.path.basename(f):<28} 真 {gt:<9} 预测 {r.plate_no or '-':<9} "
              f"{'OK' if hit else 'XX'}  ({r.color}, {r.elapsed_ms:.0f}ms)")

    n = len(cases)
    print(f'\n== 端到端车牌号（{n} 张有真值）==')
    print(f'  完全正确 {exact}/{n} = {exact / max(1, n):.3f}')
    if skipped:
        print(f'  已排除 {len(skipped)} 张非标准样本（号码两行排版，非真实车牌图）：'
              + ', '.join(skipped))
    return {'n': n, 'exact_match': exact / max(1, n),
            'skipped_nonstandard': skipped, 'rows': rows}


# ==================== 4. 位数符合率（无车牌号真值时） ====================
def eval_length(pipe, sample=150):
    files = sorted(glob.glob(os.path.join(COLOR_DATA, 'images', '*.jpg')))
    if sample and len(files) > sample:
        step = max(1, len(files) // sample)
        files = files[::step][:sample]
    ok = 0
    per = {}
    for f in files:
        gt = os.path.basename(f).split('_')[0]
        r = pipe.run(f)
        hit = (r.n_chars == EXPECTED_LEN.get(r.color))
        ok += hit
        st = per.setdefault(gt, [0, 0])
        st[0] += 1
        st[1] += hit
    n = len(files)
    print(f'\n== 字符位数符合率（plateData300 抽样 {n} 张）==')
    print(f'  符合 {ok}/{n} = {ok / max(1, n):.3f}')
    for c, (t, h) in sorted(per.items()):
        print(f'    {c:<7} {h}/{t} = {h / max(1, t):.3f}')
    return {'n': n, 'length_ok': ok / max(1, n),
            'per_class': {c: {'n': t, 'ok': h} for c, (t, h) in per.items()}}


def main(argv=None):
    ap = argparse.ArgumentParser(description='统一评估')
    ap.add_argument('--color', action='store_true')
    ap.add_argument('--detect', action='store_true')
    ap.add_argument('--gt', action='store_true')
    ap.add_argument('--length', action='store_true')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--sample', type=int, default=150)
    ap.add_argument('--no-yolo', action='store_true', help='关闭 YOLO，做消融对比')
    ap.add_argument('--device', default=None)
    args = ap.parse_args(argv)

    if not any([args.color, args.detect, args.gt, args.length, args.all]):
        args.all = True

    pipe = PlatePipeline(device=args.device, use_yolo=not args.no_yolo)
    print('pipeline:', pipe.status())

    report = {'status': pipe.status(), 'use_yolo': not args.no_yolo}
    t0 = time.time()
    if args.all or args.color:
        report['color'] = eval_color(pipe)
    if args.all or args.detect:
        report['detect'] = eval_detect(pipe)
    if args.all or args.gt:
        report['end2end'] = eval_gt(pipe)
    if args.all or args.length:
        report['length'] = eval_length(pipe, sample=args.sample)
    report['total_sec'] = round(time.time() - t0, 1)

    out = os.path.join(RUNS, 'eval')
    os.makedirs(out, exist_ok=True)
    tag = 'with_yolo' if not args.no_yolo else 'hsv_only'
    path = os.path.join(out, f'report_{tag}.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f'\n报告已写入 {path}  （用时 {report["total_sec"]}s）')
    return report


if __name__ == '__main__':
    main()

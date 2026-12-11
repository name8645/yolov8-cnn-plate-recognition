# -*- coding: utf-8 -*-
"""训练 YOLO 车牌检测器（单类 plate）。

为什么需要它
------------
旧流程的定位是 HSV 色块统计（legacy/getplate.py: find_card），只用蓝色阈值。
在真实整车图上的表现：35 张 CCPD/实拍场景图里 25 张定位或分割失败，
走通的几张也只吐出 1~4 个字符（见 legacy/external_test_README.md）。
颜色掩码会被车身颜色、天空反光、黄框标注骗走，这是方法本身的上限，不是调参问题。

数据从哪来
----------
仓库里没有带框的检测数据集（plateData300 只有底色标签，external_test 的 28 张
CCPD 场景图自带黄框标注，不能拿来训练）。所以用**合成**：
    前景 = data/plates_color + data/plates_ext 的 313 张真实整牌裁剪图
    背景 = 程序化生成的"车尾 + 地面 + 墙/天空"场景（含车身色、尾灯、阴影）
    合成 = 随机缩放/旋转/透视/亮度/模糊/JPEG 噪声后贴到背景上
这个做法的上限取决于"真实车牌外观 × 合成上下文"的多样性。它教得会模型
"车牌长什么样、通常贴在车尾中间"，教不会真实世界的全部光照。

⚠️ 合成数据集必须落在**纯 ASCII 路径**：ultralytics 内部用 cv2.imread 读图，
中文路径会静默返回 None，训练直接 0 张图。

用法：
    python -m platesys.train_detect                 # 生成数据 + 训练
    python -m platesys.train_detect --rebuild       # 强制重建合成数据
    python -m platesys.train_detect --epochs 40
"""
import argparse
import glob
import json
import os
import random
import shutil

import cv2
import numpy as np

from .config import (COLOR_DATA, DETECT_BASE, DETECT_BATCH, DETECT_CKPT,
                     DETECT_DATA, DETECT_EPOCHS, DETECT_IMGSZ, DETECT_MODEL,
                     DETECT_SYNTH_TRAIN, DETECT_SYNTH_VAL, MANIFESTS, PLATES_EXT,
                     RUNS, SCENES, WEIGHTS)

IMG = 640


# ==================== 素材收集 ====================
def collect_plates():
    """所有整牌裁剪图（前景素材）。"""
    out = []
    for split in ('train', 'val', 'test'):
        for color in ('blue', 'green', 'yellow'):
            out += glob.glob(os.path.join(COLOR_DATA, split, color, '*.jpg'))
    for color in ('blue', 'green', 'yellow'):
        out += glob.glob(os.path.join(PLATES_EXT, color, '*.png'))
    return sorted(out)


# ==================== 程序化背景 ====================
def _noise(h, w, scale=8, mono=True):
    """低频噪声。mono=True 时三通道同值（灰噪），比彩色噪声更像真实路面/墙面。"""
    if mono:
        small = np.random.randint(0, 256, (max(2, h // scale), max(2, w // scale), 1),
                                  dtype=np.uint8)
    else:
        small = np.random.randint(0, 256, (max(2, h // scale), max(2, w // scale), 3),
                                  dtype=np.uint8)
    out = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    return out[:, :, None] if out.ndim == 2 else out


def _car_scene(h, w):
    """程序化车尾：地面 + 车身 + 保险杠 + 尾灯 + 反光。

    返回 (img, body_rect)。body_rect 用来把车牌贴到车身下部中间——
    如果只按整图随机贴，牌会飘在墙面上，模型学到的上下文就是错的。
    """
    img = np.zeros((h, w, 3), np.uint8)

    # 地面
    ground_y = int(h * np.random.uniform(0.66, 0.82))
    g = int(np.random.randint(45, 115))
    img[ground_y:] = (g + 10, g + 8, g + 6)
    img[ground_y:] = np.clip(
        img[ground_y:].astype(np.int16) + (_noise(h - ground_y, w, 6).astype(np.int16) - 128) // 5,
        0, 255)

    # 背景墙 / 天空
    sky = int(np.random.randint(95, 205))
    img[:ground_y] = (sky, sky + np.random.randint(-6, 6), sky + np.random.randint(-6, 6))
    img[:ground_y] = np.clip(
        img[:ground_y].astype(np.int16) + (_noise(ground_y, w, 14).astype(np.int16) - 128) // 8,
        0, 255)

    # 车身：圆角矩形，颜色从常见车色里取
    body_colors = [(30, 30, 32), (200, 200, 205), (40, 40, 120), (35, 35, 45),
                   (150, 40, 40), (90, 90, 95), (20, 60, 40), (60, 90, 130)]
    bc = body_colors[np.random.randint(len(body_colors))]
    bw = int(w * np.random.uniform(0.60, 0.98))
    bh = int(h * np.random.uniform(0.32, 0.50))
    bx = int((w - bw) // 2 + np.random.randint(-int(w * 0.06), int(w * 0.06) + 1))
    by = ground_y - bh
    x1, y1 = max(0, bx), max(0, by)
    x2, y2 = min(w, bx + bw), min(h, by + bh)
    cv2.rectangle(img, (x1, y1), (x2, y2), bc, -1)

    # 保险杠：车身下部一条略暗的横带，车牌就贴在这条带上
    bar_h = max(6, int(bh * 0.30))
    cv2.rectangle(img, (x1, y2 - bar_h), (x2, y2),
                  tuple(max(0, int(c * 0.72)) for c in bc), -1)

    # 尾灯
    lw = max(6, int(bw * 0.15))
    lh = max(5, int(bh * 0.20))
    for side in (0, 1):
        lx = x1 + 4 if side == 0 else x2 - lw - 4
        ly = y1 + int(bh * 0.18)
        cv2.rectangle(img, (lx, ly), (lx + lw, ly + lh),
                      (20, 30, 190) if np.random.rand() < 0.8 else (200, 200, 200), -1)

    # 车身反光
    if np.random.rand() < 0.6:
        cv2.line(img, (x1 + 8, y1 + 6), (x2 - 8, y1 + 6),
                 tuple(min(255, c + 45) for c in bc), 2)
    return img, (x1, y1, x2, y2)


def _texture_bg(h, w):
    kind = np.random.randint(3)
    if kind == 0:                       # 沥青/水泥
        base = np.random.randint(50, 150)
        img = np.full((h, w, 3), base, np.uint8)
        img = np.clip(img.astype(np.int16) + _noise(h, w, 4).astype(np.int16) // 4,
                      0, 255).astype(np.uint8)
    elif kind == 1:                     # 天空 + 路面
        img = np.zeros((h, w, 3), np.uint8)
        horizon = int(h * np.random.uniform(0.35, 0.6))
        img[:horizon] = (np.random.randint(150, 220),) * 3
        img[horizon:] = (np.random.randint(60, 100),) * 3
    else:                               # 杂乱背景（远景绿化/建筑），低频大色块 + 强模糊
        img = _noise(h, w, 40, mono=False)
        img = cv2.GaussianBlur(img, (0, 0), 6)
        img = cv2.addWeighted(img, 0.55,
                              np.full_like(img, 110), 0.45, 0)
        img[:, :, 1] = np.clip(img[:, :, 1].astype(np.int16) + 40, 0, 255)
    if np.random.rand() < 0.5:
        k = int(np.random.choice([3, 5, 7]))
        img = cv2.GaussianBlur(img, (k, k), 0)
    return img


def make_background(h=IMG, w=IMG, bg_dir=None):
    """返回 (背景图, 车身框或 None)。"""
    if np.random.rand() < 0.72:
        return _car_scene(h, w)
    return _texture_bg(h, w), None


# ==================== 真实标注图（域适配） ====================
def real_labeled():
    """返回 [(图片绝对路径, [框...]), ...]——仓库里**唯一**带精确框的真实数据。

    data/manifests/plates_manifest.json 记录每张整牌图在原图中的 box 与原图尺寸，
    manifest.json 记录场景图文件名与原始 source 的映射，按 source 关联即可还原。

    为什么必须把它们混进训练集：
        纯合成数据训出来的检测器只在合成分布上好看（val mAP 0.99），
        换到真实整车图就退化成"框住大半个画面"。合成域和真实域之间的
        纹理、光照、景深差异，靠调合成参数补不上，只能喂真实样本。
    """
    try:
        with open(os.path.join(MANIFESTS, 'manifest.json'), encoding='utf-8') as f:
            man = json.load(f)
        with open(os.path.join(MANIFESTS, 'plates_manifest.json'), encoding='utf-8') as f:
            pm = json.load(f)
    except Exception:
        return []
    src2file = {m['source']: m['file'] for m in man if m.get('source')}
    grouped = {}
    for p in pm:
        f = src2file.get(p.get('source'))
        if f and p.get('box'):
            grouped.setdefault(f, []).append(tuple(int(v) for v in p['box']))
    out = []
    for f, boxes in grouped.items():
        path = os.path.join(SCENES, f)
        if os.path.exists(path):
            out.append((path, boxes))
    return sorted(out)


def _add_real_samples(root, split, reps):
    """把真实标注图写进数据集的 images/ + labels/。

    reps 是重复次数：真实图只有个位数，不重复的话在 1600 张里占比不到 0.5%，
    梯度上几乎不可见。重复到 5%~8% 能让模型"记住真实域长什么样"，
    又不足以过拟合这几张（过拟合了合成验证集会掉，能看出来）。
    """
    items = real_labeled()
    if not items:
        return 0
    # 先清掉上一次写入的真实样本：reps 变了以后旧文件会残留，
    # 而它们不在 manifest 的计数里，_trim_stale 管不到。前缀精确匹配，不碰合成样本。
    prefix = f'{split}_real_'
    for sub, ext in (('images', '.jpg'), ('labels', '.txt')):
        d = os.path.join(root, sub, split)
        if not os.path.isdir(d):
            continue
        for fn in os.listdir(d):
            if fn.startswith(prefix) and fn.endswith(ext):
                os.remove(os.path.join(d, fn))
    n = 0
    for i in range(reps):
        for j, (path, boxes) in enumerate(items):
            bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            h, w = bgr.shape[:2]
            name = f'{split}_real_{i:02d}_{j:02d}'
            cv2.imwrite(os.path.join(root, 'images', split, name + '.jpg'), bgr,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            lines = []
            for (x1, y1, x2, y2) in boxes:
                cx, cy = (x1 + x2) / 2.0 / w, (y1 + y2) / 2.0 / h
                bw, bh = (x2 - x1) / float(w), (y2 - y1) / float(h)
                lines.append(f'0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}')
            with open(os.path.join(root, 'labels', split, name + '.txt'), 'w') as f:
                f.write('\n'.join(lines))
            n += 1
    return n


# ==================== 数据集落盘 ====================
def _warp_plate(plate, max_angle=6, persp=0.030):
    h, w = plate.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + (np.random.uniform(-persp, persp, src.shape) * [w, h]).astype(np.float32)
    plate = cv2.warpPerspective(plate, cv2.getPerspectiveTransform(src, dst), (w, h),
                                borderMode=cv2.BORDER_REPLICATE)

    ang = np.random.uniform(-max_angle, max_angle)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    warped = cv2.warpAffine(plate, M, (nw, nh), flags=cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_REPLICATE)
    return warped, (nw, nh)


def _paste(canvas, patch, cx, cy):
    """把 patch 贴到 canvas 的 (cx, cy) 中心，返回贴上去的轴对齐框。"""
    H, W = canvas.shape[:2]
    ph, pw = patch.shape[:2]
    x1, y1 = int(cx - pw / 2), int(cy - ph / 2)
    x2, y2 = x1 + pw, y1 + ph
    sx1, sy1 = max(0, x1), max(0, y1)
    sx2, sy2 = min(W, x2), min(H, y2)
    if sx2 - sx1 < 8 or sy2 - sy1 < 6:
        return None
    canvas[sy1:sy2, sx1:sx2] = patch[sy1 - y1:sy2 - y1, sx1 - x1:sx2 - x1]
    return (sx1, sy1, sx2, sy2)


def _box_overlap(a, b):
    """两个框的交集面积 / 较小框面积。用于防止两块车牌叠在一起。"""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    sa = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    sb = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(min(sa, sb))


def _light(img):
    """整体亮度/对比度扰动 + 轻微模糊 + JPEG 噪声。"""
    a = np.random.uniform(0.75, 1.25)
    b = np.random.uniform(-25, 25)
    img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    if np.random.rand() < 0.3:
        img = cv2.GaussianBlur(img, (3, 3), np.random.uniform(0.3, 1.2))
    if np.random.rand() < 0.4:
        q = np.random.randint(35, 90)
        ok, buf = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img


def synth_one(plate_paths, size=IMG, bg_dir=None):
    img, body = make_background(size, size, bg_dir)
    labels = []
    n = 1 if np.random.rand() < 0.85 else 2
    # 22% 的样本做成"车牌特写"：牌宽占画面 52%~92%，几乎填满。
    # 不加这个 regime，模型只见过"车牌是小目标"的构图，遇到特写会给出
    # 只框住牌一部分的框（实测 data/demo/Car.jpg 只框到 54% 宽度，右侧字符被切掉）。
    closeup = np.random.rand() < 0.22

    for k in range(n):
        p = cv2.imdecode(np.fromfile(np.random.choice(plate_paths), dtype=np.uint8),
                         cv2.IMREAD_COLOR)
        if p is None:
            continue

        # ---- 尺寸 ----
        if closeup and k == 0:
            target_w = int(size * np.random.uniform(0.52, 0.92))
        else:
            target_w = int(size * np.random.uniform(0.07, 0.38))
        s = target_w / p.shape[1]
        p = cv2.resize(p, (target_w, max(6, int(p.shape[0] * s))),
                       interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        p, _ = _warp_plate(p)
        if np.random.rand() < 0.4:
            p = _light(p)

        # ---- 位置 ----
        if closeup and k == 0:
            # 特写分两种落点：居中（纯牌面截图）和偏下（车尾近景，牌占大半但仍在保险杠高度）。
            # 只有居中一种时，模型没见过"大牌 + 偏下"的构图，实测 data/demo/Car.jpg
            # （牌宽 67%、位于画面 55%~83% 高度）会被框成整个下半幅。
            if np.random.rand() < 0.5:
                cx = size * np.random.uniform(0.42, 0.58)
                cy = size * np.random.uniform(0.42, 0.58)
            else:
                cx = size * np.random.uniform(0.40, 0.60)
                cy = size * np.random.uniform(0.60, 0.82)
        elif body is not None and k == 0:
            # 贴在车身下部中间（保险杠位置），允许一定横向偏移
            bx1, by1, bx2, by2 = body
            bw, bh = bx2 - bx1, by2 - by1
            cx = bx1 + bw * np.random.uniform(0.36, 0.64)
            cy = by1 + bh * np.random.uniform(0.72, 0.92)
        elif body is not None:
            bx1, by1, bx2, by2 = body
            cx = np.random.uniform(bx1, bx2)
            cy = np.random.uniform(by1, by2)
        else:
            cx = np.random.uniform(0.12, 0.88) * size
            cy = np.random.uniform(0.12, 0.88) * size

        # 先算落点再决定要不要贴：若和已贴的车牌重叠就整块放弃，
        # 否则会在图上留下"贴了但没标"的车牌，变成假负样本。
        ph, pw = p.shape[:2]
        x1, y1 = int(cx - pw / 2), int(cy - ph / 2)
        sx1, sy1 = max(0, x1), max(0, y1)
        sx2, sy2 = min(size, x1 + pw), min(size, y1 + ph)
        if sx2 - sx1 < 8 or sy2 - sy1 < 6:
            continue
        # 车牌必须基本完整落在画面内。半截车牌配上"只框可见部分"的标注，
        # 会把"框不贴边"的错误示范喂给模型——真实检测器应当拒绝出画目标。
        if (sx2 - sx1) < 0.88 * pw or (sy2 - sy1) < 0.88 * ph:
            continue
        cand = (sx1, sy1, sx2, sy2)
        if any(_box_overlap(cand, b) > 0.05 for b in labels):
            continue
        img[sy1:sy2, sx1:sx2] = p[sy1 - y1:sy2 - y1, sx1 - x1:sx2 - x1]
        labels.append(cand)

    img = _light(img)
    return img, labels


# ==================== 数据集落盘 ====================
def _read_manifest(root):
    p = os.path.join(root, 'manifest.json')
    if os.path.exists(p):
        try:
            with open(p, encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _trim_stale(root, now, old):
    """删掉上一次生成、这一次没有覆写的尾部样本。范围严格限定为
    images/<split>/<split>_NNNNN.jpg 与同名 .txt，不做任何目录级删除。"""
    removed = 0
    for split, n in now.items():
        prev = int(old.get(split) or 0)
        for i in range(n, prev):
            name = f'{split}_{i:05d}'
            for rel in (('images', split, name + '.jpg'),
                        ('labels', split, name + '.txt')):
                p = os.path.join(root, *rel)
                if os.path.exists(p):
                    os.remove(p)
                    removed += 1
    if removed:
        print(f'  清理上次残留样本 {removed} 个文件')


def build_dataset(root=DETECT_DATA, n_train=DETECT_SYNTH_TRAIN,
                  n_val=DETECT_SYNTH_VAL, force=False):
    yaml_path = os.path.join(root, 'data.yaml')
    if os.path.exists(yaml_path) and not force:
        print(f'合成数据集已存在，跳过生成：{root}（--rebuild 可强制重建）')
        return yaml_path
    if not root.isascii():
        raise ValueError(f'合成数据集路径必须为纯 ASCII，当前为 {root}')

    plates = collect_plates()
    if not plates:
        raise FileNotFoundError('没有找到任何整牌裁剪图，检查 data/plates_color')
    print(f'前景素材 {len(plates)} 张，生成 train {n_train} / val {n_val} 到 {root}')

    if os.path.exists(root):
        # 不整目录删除：上一次生成的文件直接原地覆写即可（同名同数量）。
        # 只有当上一次生成的图比这次多时，才会残留多余样本——用 manifest 记下数量，
        # 下次生成前按 manifest 精确清理多余的尾部文件，避免误删目录里的其他东西。
        old = _read_manifest(root)
        print(f'目标目录已存在，原地覆写（上次 train={old.get("train")} val={old.get("val")}）')
    for split, n in (('train', n_train), ('val', n_val)):
        os.makedirs(os.path.join(root, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(root, 'labels', split), exist_ok=True)
        for i in range(n):
            # 5% 负样本（无车牌），压低误检
            if np.random.rand() < 0.05:
                img, _ = make_background()
                img = _light(img)
                labels = []
            else:
                img, labels = synth_one(plates)
            name = f'{split}_{i:05d}'
            cv2.imwrite(os.path.join(root, 'images', split, name + '.jpg'), img,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            lines = []
            for (x1, y1, x2, y2) in labels:
                cx, cy = (x1 + x2) / 2 / IMG, (y1 + y2) / 2 / IMG
                bw, bh = (x2 - x1) / IMG, (y2 - y1) / IMG
                lines.append(f'0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}')
            with open(os.path.join(root, 'labels', split, name + '.txt'), 'w') as f:
                f.write('\n'.join(lines))
        print(f'  {split}: {n} 张')

    # 真实标注图混入训练集（域适配）。val 不放真实图：
    # 合成 val 用来盯"合成域有没有训坏"，真实图的效果由 evaluate.py 单独量。
    #
    # 重复次数刻意压得很低（~1.5%）。试过 6%：那 6 张真实图被重复 16 次后，
    # 模型记住了它们的构图，训练内 IoU 冲到 0.96，但训练外的 data/demo/Car.jpg
    # 置信度掉到 0.06、框住半个画面——过拟合到"只认这 6 张"比不混还糟。
    reps = max(1, int(round(n_train * 0.015 / max(1, len(real_labeled())))))
    n_real = _add_real_samples(root, 'train', reps)
    if n_real:
        print(f'  真实标注图混入 {n_real} 张（{len(real_labeled())} 张 × {reps} 次）')

    with open(os.path.join(root, 'manifest.json'), 'w', encoding='utf-8') as f:
        json.dump({'train': n_train, 'val': n_val, 'imgsz': IMG}, f)
    # 清掉上次多出来的尾部样本（只删本次未覆写的编号，范围可控）
    _trim_stale(root, {'train': n_train, 'val': n_val}, old)

    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(f"path: {root}\ntrain: images/train\nval: images/val\n"
                f"names:\n  0: plate\n")
    print(f'data.yaml -> {yaml_path}')
    return yaml_path


# ==================== 训练 ====================
def main(argv=None):
    ap = argparse.ArgumentParser(description='训练 YOLO 车牌检测器（合成数据）')
    ap.add_argument('--epochs', type=int, default=DETECT_EPOCHS)
    ap.add_argument('--batch', type=int, default=DETECT_BATCH)
    ap.add_argument('--imgsz', type=int, default=DETECT_IMGSZ)
    ap.add_argument('--rebuild', action='store_true')
    ap.add_argument('--n-train', type=int, default=DETECT_SYNTH_TRAIN)
    ap.add_argument('--n-val', type=int, default=DETECT_SYNTH_VAL)
    ap.add_argument('--device', default='0')
    args = ap.parse_args(argv)

    yaml_path = build_dataset(n_train=args.n_train, n_val=args.n_val, force=args.rebuild)

    from ultralytics import YOLO

    os.makedirs(WEIGHTS, exist_ok=True)
    if os.path.exists(DETECT_BASE):
        base = DETECT_BASE
        print(f'使用本地预训练骨干 {base}（微调）')
    elif DETECT_MODEL.endswith('.pt'):
        base = DETECT_MODEL
        print(f'本地无预训练权重，尝试拉取 {base} ...（失败则退回 yaml 从头训练）')
        try:
            from ultralytics import YOLO as _Y
            _Y(base)
        except Exception as exc:
            print(f'[warn] 拉取失败：{exc}')
            base = 'yolov8n.yaml'
    else:
        base = DETECT_MODEL
        print(f'从头训练（{base}）：单类检测 + 合成数据，不需要 ImageNet 预训练也能收敛')

    proj = os.path.join(RUNS, 'detect')
    os.makedirs(proj, exist_ok=True)
    model = YOLO(base)
    # amp=False：ultralytics 开启 AMP 时会先下载 yolo26n.pt 做数值自检，
    # 本机直连 GitHub release 只有几十 KB/s，会把训练卡死在自检阶段。
    # 纯 FP32 训练对 yolov8n + 单类检测的收敛没有影响，换来的是**完全离线可跑**。
    model.train(data=yaml_path, epochs=args.epochs, batch=args.batch,
                imgsz=args.imgsz, device=args.device, workers=0,
                project=proj, name='train', exist_ok=True,
                seed=0, plots=False, verbose=True, amp=False)

    best = os.path.join(proj, 'train', 'weights', 'best.pt')
    if not os.path.exists(best):
        raise FileNotFoundError(f'训练未产出权重：{best}')
    shutil.copyfile(best, DETECT_CKPT)
    print(f'权重已保存: {DETECT_CKPT}')

    # 验证集指标
    metrics = {}
    try:
        m = model.val(data=yaml_path, imgsz=args.imgsz, device=args.device,
                      project=proj, name='val', exist_ok=True, plots=False)
        metrics = {'mAP50': float(m.box.map50), 'mAP50-95': float(m.box.map),
                   'precision': float(m.box.mp), 'recall': float(m.box.mr)}
        print(f"val mAP50={metrics['mAP50']:.4f}  mAP50-95={metrics['mAP50-95']:.4f}  "
              f"P={metrics['precision']:.4f}  R={metrics['recall']:.4f}")
    except Exception as exc:                                  # pragma: no cover
        print(f'[warn] val 失败：{exc}')

    with open(os.path.join(proj, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump({'epochs': args.epochs, 'imgsz': args.imgsz, 'batch': args.batch,
                   'n_train': args.n_train, 'n_val': args.n_val, **metrics},
                  f, ensure_ascii=False, indent=2)
    return metrics


if __name__ == '__main__':
    main()

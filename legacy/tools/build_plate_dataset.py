"""从 CBLPRD 的 LMDB 中构建 300 张真实车牌练习集（底色标注）。

流程：LMDB 抽图 -> 解码校验 -> 尺寸/清晰度过滤 -> 底色判定 -> 近重复去重
      -> 按组划分 train/val/test -> 统一缩放到 240x80 -> 写 labels.csv

用法：
    python tools/build_plate_dataset.py <data.mdb> [--target 300] [--out ../plateData300]
"""
import argparse
import csv
import hashlib
import io
import json
import os
import sys

import numpy as np
from PIL import Image

# 底色判定置信下限：低于此值的样本多为反光/过曝导致色相偏移，直接丢弃
MIN_COLOR_SCORE = 0.075

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lmdb_extract as L  # noqa: E402


def classify_color(rgb):
    """按高饱和像素的色相峰值判底色，返回 (label, score)。

    白色字符饱和度低会被排除，取剩余像素（即车牌底色）的色相直方图峰值。
    实测色相分布（全库 9600+ 张）在 30-44 和 46-54 两段各有空档：前者是「大型
    新能源黄绿双拼号牌」，后者是蓝绿过渡（反光/过曝导致的青白色），两者都既不算
    纯黄也不算纯蓝绿，统一剔除：
      黄 13-32 / 黄绿双拼 33-45 / 过渡 46-54 / 绿 55-99 / 蓝 100-140（OpenCV H，0-179）
    """
    import cv2
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
    H, S, V = hsv[:, :, 0].astype(np.int16), hsv[:, :, 1].astype(np.int16), hsv[:, :, 2].astype(np.int16)
    m = (S > 95) & (V > 65)
    if m.sum() < 400:
        return "other", 0.0
    h = H[m]
    hist = np.bincount(h, minlength=180).astype(float)
    hist = np.convolve(hist, np.ones(7) / 7, "same")
    peak = int(np.argmax(hist))
    ratio = float(hist[peak] / hist.sum()) if hist.sum() else 0.0

    # 优势比门槛：峰值只能说明「最多」，说明不了「压倒」。
    # 实测蓝牌会被绿漆反光拉成绿峰、黄牌会被橙色边缘拉偏，用像素占比二次把关：
    #   绿 → 绿像素 / 蓝像素 ≥ 2；黄 → 黄像素 ≥ 50%；蓝 → 蓝像素 ≥ 绿像素
    n = float(len(h))
    f_y = float(((h >= 13) & (h <= 32)).sum()) / n
    f_g = float(((h >= 55) & (h <= 99)).sum()) / n
    f_b = float(((h >= 100) & (h <= 140)).sum()) / n

    if 13 <= peak <= 32:
        color = "yellow"
        if f_y < 0.50:
            return "other", ratio
    elif 33 <= peak <= 45:
        color = "green_yellow"
    elif 46 <= peak <= 54:
        color = "other"
    elif 55 <= peak <= 99:
        color = "green"
        if f_b > 0 and f_g / f_b < 2.0:
            return "other", ratio
    elif 100 <= peak <= 140:
        color = "blue"
        if f_b < f_g:
            return "other", ratio
    else:
        return "other", ratio
    if ratio < 0.05:
        return "other", ratio
    return color, ratio


def dhash(rgb, size=8):
    g = np.array(Image.fromarray(rgb).convert("L").resize((size + 1, size), Image.LANCZOS), dtype=np.int16)
    diff = g[:, 1:] > g[:, :-1]
    bits = 0
    for v in diff.flatten():
        bits = (bits << 1) | int(v)
    return bits


def hamming(a, b):
    return bin(a ^ b).count("1")


def sharpness(rgb):
    g = np.array(Image.fromarray(rgb).convert("L"), dtype=np.float32)
    if g.shape[0] < 3 or g.shape[1] < 3:
        return 0.0
    lap = (4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
    return float(lap.var())


def collect(mdb_path, min_w=70, min_h=22):
    data = L.load(mdb_path)
    ps = L.guess_pagesize(data)
    items = []
    dropped = {"decode": 0, "small": 0, "aspect": 0, "other_color": 0, "green_yellow": 0, "low_score": 0}
    for key, val in L.iter_pairs(data, ps):
        if val[:2] != b"\xff\xd8":
            continue
        try:
            im = Image.open(io.BytesIO(val))
            im.load()
            im = im.convert("RGB")
        except Exception:
            dropped["decode"] += 1
            continue
        w, h = im.size
        if w < min_w or h < min_h:
            dropped["small"] += 1
            continue
        ar = w / h
        if not (2.0 < ar < 6.0):
            dropped["aspect"] += 1
            continue
        arr = np.array(im)
        color, score = classify_color(arr)
        if color == "green_yellow":
            dropped["green_yellow"] += 1
            continue
        if color == "other":
            dropped["other_color"] += 1
            continue
        if score < MIN_COLOR_SCORE:
            dropped["low_score"] += 1
            continue
        items.append({
            "key": key.decode("utf-8", "replace"),
            "img": im,
            "color": color,
            "cscore": round(score, 3),
            "sharp": round(sharpness(arr), 1),
            "hash": dhash(arr),
            "size": (w, h),
            "sha": hashlib.md5(val).hexdigest()[:12],
        })
    return items, dropped


def pick(items, target, ratios):
    """按目标比例配额挑选；某色不足时缺口由有余量的色补上，保证总数达标。"""
    by_color = {}
    for it in items:
        by_color.setdefault(it["color"], []).append(it)
    for group in by_color.values():
        group.sort(key=lambda x: -x["sharp"])
    quota = {c: int(round(target * r)) for c, r in ratios.items()}
    chosen, leftover = [], {}
    for color, group in by_color.items():
        want = min(quota.get(color, 0), len(group))
        chosen.extend(group[:want])
        leftover[color] = group[want:]
    short = target - len(chosen)
    while short > 0:
        pool = [(c, g) for c, g in leftover.items() if g]
        if not pool:
            break
        c, g = max(pool, key=lambda kv: len(kv[1]))
        chosen.append(g.pop(0))
        short -= 1
    chosen.sort(key=lambda x: -x["sharp"])
    return chosen[:target]


def dedupe(items, thr=10):
    kept = []
    for it in items:
        if any(hamming(it["hash"], k["hash"]) <= thr for k in kept):
            continue
        kept.append(it)
    return kept


def group_ids(items, thr=16):
    """近似同源（同一块牌的多帧）归为一组，避免跨集合泄漏。

    用并查集做传递闭包：A~B、B~C 则三者同组。单链贪心会漏掉"A 和 C 不相似
    但都跟 B 相似"的情况，导致同牌多帧被分到不同集合。
    """
    n = len(items)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        for j in range(i + 1, n):
            if hamming(items[i]["hash"], items[j]["hash"]) <= thr:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    roots = {}
    for i, it in enumerate(items):
        root = find(i)
        it["group"] = roots.setdefault(root, len(roots))
    return len(roots)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mdb")
    ap.add_argument("--target", type=int, default=300)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out = args.out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plateData300")
    items, dropped = collect(args.mdb)
    from collections import Counter
    print("可用候选: %d" % len(items))
    print("丢弃明细:", dropped)
    print("底色分布:", dict(Counter(i["color"] for i in items)))

    items = dedupe(items, thr=10)
    print("去重后:", len(items))

    ratios = {"blue": 0.45, "green": 0.35, "yellow": 0.20}
    chosen = pick(items, args.target, ratios)
    # 哈希改在「最终落盘的 240x80 图」上重算：原图哈希与缩放后哈希不一致，
    # 会导致分组判断和实际交付的图对不上，跨集合近重复就漏检了。
    for it in chosen:
        it["rimg"] = it["img"].resize((240, 80), Image.LANCZOS)
        it["hash"] = dhash(np.array(it["rimg"]))
    n_groups = group_ids(chosen, thr=12)
    print("入选 %d 张，同源组 %d 个，最大组 %d 张"
          % (len(chosen), n_groups, max(Counter(it["group"] for it in chosen).values())))

    # 按组划分：组不拆散（防泄漏），同时在每种底色内部按「图片数」配额分配，
    # 避免大组整块落进同一个集合导致比例失衡。
    rng = np.random.RandomState(42)
    groups = {}
    for it in chosen:
        groups.setdefault(it["group"], []).append(it)
    split_of_group = {}
    for color in ("blue", "green", "yellow"):
        gids = [g for g, its in groups.items() if its[0]["color"] == color]
        rng.shuffle(gids)
        total = sum(len(groups[g]) for g in gids)
        want = {"train": int(round(total * 0.70)), "val": int(round(total * 0.15)),
                "test": total - int(round(total * 0.70)) - int(round(total * 0.15))}
        got = {"train": 0, "val": 0, "test": 0}
        # 大组先分，分给「距离配额缺口最大」的集合
        for g in sorted(gids, key=lambda x: -len(groups[x])):
            sp = max(("train", "val", "test"), key=lambda s: want[s] - got[s])
            split_of_group[g] = sp
            got[sp] += len(groups[g])

    # 硬校验：任何一对「近重复但跨集合」的图，直接把两个组合并成一组，
    # 只调 split 会来回拉扯，合并才收敛。
    for _ in range(5):
        moved = 0
        for i, a in enumerate(chosen):
            for b in chosen[i + 1:]:
                ga, gb = a["group"], b["group"]
                if ga == gb:
                    continue
                if hamming(a["hash"], b["hash"]) <= 13:
                    for it in chosen:
                        if it["group"] == gb:
                            it["group"] = ga
                    split_of_group.pop(gb, None)
                    moved += 1
        if not moved:
            break
    n_groups = len({it["group"] for it in chosen})
    print("跨集合泄漏修复后：同源组 %d 个" % n_groups)

    rows = []
    counts = Counter()
    flat_dir = os.path.join(out, "images")
    os.makedirs(flat_dir, exist_ok=True)
    for idx, it in enumerate(sorted(chosen, key=lambda x: (x["color"], x["key"]))):
        split = split_of_group[it["group"]]
        counts[(split, it["color"])] += 1
        name = "%s_%03d.jpg" % (it["color"], idx + 1)
        img = it["rimg"]
        img.save(os.path.join(flat_dir, name), quality=92)
        # 同时按 ImageFolder 结构落一份，可直接 dataset.ImageFolder(root)
        cls_dir = os.path.join(out, split, it["color"])
        os.makedirs(cls_dir, exist_ok=True)
        img.save(os.path.join(cls_dir, name), quality=92)
        rows.append([name, it["color"], "", it["key"], split, it["group"], it["size"][0], it["size"][1], it["cscore"], it["sharp"]])

    with open(os.path.join(out, "labels.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["file", "plate_color", "plate_no", "lmdb_key", "split", "group", "src_w", "src_h", "color_score", "sharpness"])
        w.writerows(rows)

    total = Counter(r[1] for r in rows)
    print("总数 %d  %s" % (len(rows), dict(total)))
    for s in ("train", "val", "test"):
        print("  %-5s %d  %s" % (s, sum(v for (sp, c), v in counts.items() if sp == s),
                                 {c: v for (sp, c), v in counts.items() if sp == s}))
    json.dump({"total": len(rows), "color": dict(total)}, open(os.path.join(out, "stats.json"), "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()

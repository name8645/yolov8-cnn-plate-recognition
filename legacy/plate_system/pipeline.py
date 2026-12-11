# -*- coding: utf-8 -*-
"""融合流程：定位 -> 底色分类 -> 按底色切字符 -> 字符识别 -> 一致性校验。

与原始 src/getplate.py 的关系：
    原始流程只认蓝牌（find_card 靠蓝色像素的逐行逐列统计定位），后面的分割和识别
    都建立在"蓝底白字"这个前提上。本流程把三件事拆开并串起来：

    1. 定位：HSV 三色掩码（蓝/绿/黄）统一提候选框，不再写死蓝色；
       HSV 只负责"哪里可能有牌"，最终是什么底色交给 CNN 判定。
    2. 底色：PlateColorNet 输出 3 类概率。这个结果不只是个标签，
       它决定下一步的字符极性——蓝牌是白字，绿牌和黄牌是黑字。
    3. 识别：按极性做二值化与垂直投影切分，逐字送 ModernCharNet。
    4. 校验：绿牌 8 位、蓝黄 7 位。底色给了长度先验，位数对不上就报警。

这就是"融合"的实际含义：底色不是并行输出的一个附加标签，而是字符识别的输入条件。
"""
import os

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from config import (CHAR_CANVAS, CHAR_SIZE, COLOR_CLASSES, COLOR_DESC,
                    COLOR_H, COLOR_W, EXPECTED_LEN)
from nets import CHAR_MAP, ModernCharNet, PlateColorNet

# HSV 区间与构建数据集时的判定区间保持一致（OpenCV H: 0-179）
HSV_RANGES = {
    'blue': ((100, 80, 60), (140, 255, 255)),
    'green': ((55, 60, 60), (99, 255, 255)),
    'yellow': ((13, 80, 80), (32, 255, 255)),
}


# ==================== 基础 IO ====================
def imread_unicode(path):
    """OpenCV 在 Windows 上读不了含中文的路径，用 numpy 中转。"""
    try:
        buf = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None


def imwrite_unicode(path, img):
    ext = os.path.splitext(path)[1] or '.jpg'
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(path)
    return ok


# ==================== 1. 定位 ====================
def _color_mask(hsv, name):
    lo, hi = HSV_RANGES[name]
    return cv2.inRange(hsv, np.array(lo), np.array(hi))


def find_candidates(bgr, max_boxes=5):
    """三色掩码取并集 -> 形态学闭运算连成整块 -> 轮廓筛选。

    返回 [(x1, y1, x2, y2), ...]，按面积从大到小。只做候选，不做判定。
    """
    H, W = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    mask = np.zeros((H, W), np.uint8)
    for name in HSV_RANGES:
        mask = cv2.bitwise_or(mask, _color_mask(hsv, name))

    # 闭运算：把被字符割断的牌面连起来；开运算：去掉零散噪点
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (7, 9)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if w < 60 or h < 18:
            continue
        if not (2.0 <= w / h <= 6.5):
            continue
        if w * h < 0.004 * H * W:
            continue
        boxes.append((x, y, x + w, y + h))

    boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    boxes = boxes[:max_boxes]

    # 输入本身就是已裁剪的车牌图时（宽高比 2.2~6），把整图也当成候选。
    # 否则 HSV 掩码在渐变绿/边框处容易断开，轮廓只框住牌的一部分，
    # 归一化后被压扁，字符全废（实测绿牌整图被切成 0,19,240,80）。
    if 2.2 <= W / float(H) <= 6.0:
        boxes.insert(0, (0, 0, W, H))
    return boxes


# ==================== 2. 底色分类 ====================
_COLOR_TF = transforms.Compose([
    transforms.Resize((COLOR_H, COLOR_W)),
    transforms.ToTensor(),      # 标准化在 PlateColorNet 内部完成
])


def load_color_net(ckpt, device):
    net = PlateColorNet(len(COLOR_CLASSES)).to(device)
    net.load_state_dict(torch.load(ckpt, map_location=device))
    net.eval()
    return net


@torch.no_grad()
def classify_color(net, crop_bgr, device):
    """返回 (底色名, 置信度, 三类概率dict)"""
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    x = _COLOR_TF(Image.fromarray(rgb)).unsqueeze(0).to(device)
    p = net(x).softmax(1)[0].cpu()
    idx = int(p.argmax())
    return COLOR_CLASSES[idx], float(p[idx]), {COLOR_CLASSES[i]: round(float(p[i]), 4)
                                               for i in range(len(COLOR_CLASSES))}


# ==================== 3. 字符切分 ====================
def normalize_plate(crop_bgr, target_h=48):
    """按高度归一化，让后面的投影阈值与图幅无关。"""
    h, w = crop_bgr.shape[:2]
    s = target_h / float(h)
    return cv2.resize(crop_bgr, (max(8, int(round(w * s))), target_h),
                      interpolation=cv2.INTER_CUBIC)


def char_mask(norm_bgr, color):
    """得到"白色=字符"的二值图。

    极性由底色分类结果决定：蓝牌是白字（顶帽变换），绿牌和黄牌是黑字（黑帽变换）。

    为什么不用灰度 + 全局 Otsu：绿牌背景是**渐变绿**，从上到下亮度跨度很大，
    单一阈值会把半块背景判成字符（实测白色像素占比 33%，字符实际只有约 15%）。
    黑帽/顶帽提取的是"比邻域暗/亮的小结构"，只对笔画响应，对背景渐变免疫。
    """
    gray = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2GRAY)
    dark_chars = color in ('green', 'yellow')

    # 核比笔画宽、比字符窄：只留下笔画级的响应
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 5))
    hat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT if dark_chars else cv2.MORPH_TOPHAT,
                           kernel)
    _, mask = cv2.threshold(hat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if mask.mean() / 255.0 > 0.45:      # 极性反了的兜底
        mask = 255 - mask

    # 去掉横贯牌面的长横线（车牌上下的浅色边框）。
    # 不去掉的话，行投影会把字符带的上下边界撑到边框上，切出的字符被纵向拉长，
    # 宽高比从应有的 0.5 变成 0.375，字符模型直接认错（实测 0→3、E→F、8→9）。
    W = mask.shape[1]
    kw = max(15, W // 2)
    lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 1)))
    if lines.any():
        mask = cv2.subtract(mask, lines)

    return mask


def _runs_from_projection(cols, th):
    """列投影 -> 连续区间列表。"""
    runs, start = [], None
    for i, v in enumerate(cols):
        if v >= th:
            if start is None:
                start = i
        elif start is not None:
            runs.append([start, i])
            start = None
    if start is not None:
        runs.append([start, len(cols)])
    return runs


def _split_wide(runs, cols, max_width, valley=0.45):
    """把过宽的区间按列投影的"谷底"拆开。

    粘连在真实车牌上很常见（字距窄、拍摄有透视）。只有宽度超过 max_width 的块才进来，
    所以这里的判据可以放宽——正常汉字本来就进不来。
    判据用块内峰值：谷底必须明显低于峰值，避免把汉字笔画中间的凹槽（如"苏"的草字头下）
    误当成分界。实测把判据放宽到中位数 0.6 会过拆，拆出的小块又被后续宽度过滤丢掉，
    总数反而更少（蓝牌 88.1%→77.8%），所以保持严格。
    """
    changed = True
    while changed:
        changed = False
        for i, (a, b) in enumerate(runs):
            if b - a <= max_width:
                continue
            lo, hi = a + int(0.30 * (b - a)), a + int(0.70 * (b - a))
            if hi - lo < 2:
                continue
            seg = cols[lo:hi]
            k = int(np.argmin(seg)) + lo
            peak = float(cols[a:b].max())
            if peak > 0 and cols[k] <= valley * peak:
                runs = runs[:i] + [[a, k], [k, b]] + runs[i + 1:]
                changed = True
                break
    return runs


def _main_run(profile, th):
    """返回 profile 中最长的连续高值区间 (start, end)。

    单个字符的列切片里，车牌上下边框会留下两条孤立亮带，字符主体在中间。
    取"最长连续段"正好跳过那些孤立亮带，比按阈值取首尾行稳得多。
    """
    best, start = (0, 0), None
    for i, v in enumerate(profile):
        if v >= th:
            if start is None:
                start = i
        elif start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    if start is not None and len(profile) - start > best[1] - best[0]:
        best = (start, len(profile))
    return best


def _merge_closest(runs, max_width):
    """合并间隔最小的一对相邻区间，用于修复被切碎的汉字（如"川"的三竖）。

    只在合并后宽度不超过 max_width 时执行，避免把相邻的两个字粘在一起。
    """
    if len(runs) < 2:
        return None
    gap, idx = None, -1
    for i in range(len(runs) - 1):
        g = runs[i + 1][0] - runs[i][1]
        if gap is None or g < gap:
            gap, idx = g, i
    if idx < 0 or (runs[idx + 1][1] - runs[idx][0]) > max_width:
        return None
    return runs[:idx] + [[runs[idx][0], runs[idx + 1][1]]] + runs[idx + 2:]


def segment_chars(norm_bgr, color, expected=None):
    """垂直投影切字符，返回 ([(x1,y1,x2,y2), ...], (band_top, band_bottom))。

    两个关键设计：

    1. 字符带**不能**用"整行投影取阈值"来定。车牌上下边框会在牌面顶部/底部留下
       贯穿的亮线（实测某行覆盖 73% 宽度），一旦按阈值取字符带，带子被撑到整个牌高，
       切出的字被纵向拉长（宽高比从 0.5 变成 0.375），字符模型立刻认错。
       改成：每个字符的列切片各自取"纵向最长连续段"，再对所有字符取中位数当字符带。
       中位数能抗单个字异常（比如数字 1 很窄、汉字很宽）。
    2. 底色给了字符位数先验（蓝黄 7、绿 8），用它收敛分割结果——多切丢最窄的，
       少切合并间隔最小的相邻块。比拍脑袋定死阈值可靠。
    """
    mask = char_mask(norm_bgr, color)
    H, W = mask.shape
    ws = (mask > 0).astype(np.uint8)

    # --- 列投影：阈值按牌高归一化，与图幅无关 ---
    cols = ws.sum(axis=0)
    col_th = max(2, int(0.12 * H))
    runs = _runs_from_projection(cols, col_th)
    # 粘连的先拆开，再做宽高过滤。
    # 上限不能拍成固定比例：0.18W 在 240 宽的牌上是 43 px，而单字符实测只有 15~20 px，
    # 两个字符粘成 34 px 的块会被当成"正常字符"整块放过（实测黄牌 31/60 张因此少切）。
    # 用底色给的位数先验反推槽宽（W/expected），单字符上限取槽宽的 0.78。
    if expected:
        max_w_split = max(0.10 * W, 0.78 * (W / expected))
    else:
        max_w_split = 0.18 * W
    runs = _split_wide(runs, cols, max_width=max_w_split)

    def slice_span(a, b):
        """列切片 [a,b) 的纵向主体范围。"""
        prof = ws[:, a:b].sum(axis=1)
        if prof.max() == 0:
            return None
        return _main_run(prof, max(1, int(0.20 * prof.max())))

    # --- 第一遍：只按宽度过滤，用来估计字符带 ---
    pieces = []
    for a, b in runs:
        if (b - a) < 0.030 * W or (b - a) > 0.30 * W:
            continue
        span = slice_span(a, b)
        if span and (span[1] - span[0]) > 0:
            pieces.append([a, span[0], b, span[1]])
    if not pieces:
        return [], (0, H)

    # --- 字符带 = 各块纵向范围的中位数 ---
    tops = sorted(p[1] for p in pieces)
    bots = sorted(p[3] for p in pieces)
    y0, y1 = tops[len(tops) // 2], bots[len(bots) // 2]
    band_h = max(1, y1 - y0)

    # --- 第二遍：按"字符带高度的相对比例"过滤，而不是按整牌高度 ---
    #   整牌高度在紧裁图和有留白的图上差异很大，用绝对比例会把正常的字滤掉。
    boxes = [p for p in pieces if (p[3] - p[1]) >= 0.55 * band_h]
    if not boxes:
        boxes = pieces

    # --- 用底色先验收敛数量 ---
    if expected:
        while len(boxes) > expected:
            # 先尝试合并：被切碎的汉字（"川"的三竖、"湘"的氵）应该合回去，
            # 直接丢最窄的会把真笔画丢掉。合并后超过单字符上限就说明是两个字，
            # 这时才退回"丢最窄的"。
            merged = _merge_closest([[b[0], b[2]] for b in boxes], max_w_split)
            if merged is not None:
                boxes = [[a, y0, b, y1] for a, b in merged]
                continue
            narrow = min(range(len(boxes)), key=lambda i: boxes[i][2] - boxes[i][0])
            boxes.pop(narrow)
        # 少切了：拆最宽的块。
        # ⚠️ 这里原来调的是 _merge_closest（合并），方向反了——数量本来就不够，
        #   再合并只会更少，循环立刻卡死在 break 上。实测这是黄牌 31/60 张少切的主因。
        # 拆分必须保证两半都够宽，否则会拆出 3~5 px 的碎片、靠碎片凑数量
        # （实测凑到 7 个但宽度是 [12,3,10,5,10,11,9]，位置全错，识别必然失败）。
        min_side = max(8, int(0.045 * W))
        while len(boxes) < expected:
            done = False
            for i in sorted(range(len(boxes)), key=lambda j: boxes[j][2] - boxes[j][0], reverse=True):
                a, b = boxes[i][0], boxes[i][2]
                if (b - a) < 2 * min_side:      # 拆不出两个合法宽度的块，换下一个
                    continue
                lo, hi = a + int(0.30 * (b - a)), a + int(0.70 * (b - a))
                if hi - lo < 2:
                    continue
                k = int(np.argmin(cols[lo:hi])) + lo
                if not (a + min_side <= k <= b - min_side):
                    continue
                boxes = boxes[:i] + [[a, y0, k, y1], [k, y0, b, y1]] + boxes[i + 1:]
                done = True
                break
            if not done:
                break       # 拆不动就如实返回，不硬凑数量

    # 统一用字符带做纵向框，保证每个字的构图完全一致
    boxes = [[b[0], y0, b[2], y1] for b in boxes]
    return [tuple(b) for b in boxes], (y0, y1)


def char_to_canvas(mask, box, band):
    """裁出单个字符，居中放到正方形黑底上，白字保持白色。

    ⚠️ 这里有个容易踩的坑：垂直方向必须用**字符带**（整条牌高）而不是像素级 bbox。
    原始 src/getplate.py 就是拿 `Plate[:, x1:x2]`（全高竖条）居中再缩放的，训练集
    characterData 里的 20x20 图也是这个构图——字符约占画布高度的 60%，上下留白。
    若改成紧致 bbox，字符会被放大撑满画布，模型直接认错（实测 0→3、E→F、8→9）。
    """
    a, _, b, _ = box
    y0, y1 = band
    sub = mask[y0:y1, a:b]
    h, w = sub.shape
    m = max(h, w)
    canvas = np.zeros((m, m), np.uint8)
    oy, ox = (m - h) // 2, (m - w) // 2
    canvas[oy:oy + h, ox:ox + w] = sub
    return cv2.resize(canvas, (CHAR_CANVAS, CHAR_CANVAS), interpolation=cv2.INTER_AREA)


# ==================== 4. 字符识别 ====================
_CHAR_TF = transforms.Compose([
    transforms.Resize((CHAR_SIZE, CHAR_SIZE)),
    transforms.ToTensor(),
])


def load_char_net(ckpt, device):
    net = ModernCharNet(len(CHAR_MAP)).to(device)
    net.load_state_dict(torch.load(ckpt, map_location=device))
    net.eval()
    return net


@torch.no_grad()
def recognize(net, canvas_list, device):
    """canvas_list: 25x25 uint8 白字黑底数组列表 -> [(字符, 置信度), ...]"""
    if not canvas_list:
        return []
    batch = torch.stack([_CHAR_TF(Image.fromarray(c)) for c in canvas_list]).to(device)
    p = net(batch).softmax(1)
    conf, idx = p.max(dim=1)
    return [(CHAR_MAP[int(i)], float(c)) for i, c in zip(idx.cpu(), conf.cpu())]


# ==================== 5. 整合 ====================
def weighted_boxes(bgr, color_net, device):
    """对每个候选框跑一次底色分类，用 面积^0.5 × 置信度 选出最可信的牌。"""
    best = None
    for (x1, y1, x2, y2) in find_candidates(bgr):
        crop = bgr[y1:y2, x1:x2]
        name, conf, probs = classify_color(color_net, crop, device)
        area = (x2 - x1) * (y2 - y1)
        score = (area ** 0.5) * conf
        if best is None or score > best['score']:
            best = {'box': (x1, y1, x2, y2), 'color': name, 'conf': conf,
                    'probs': probs, 'score': score, 'crop': crop}
    return best


def run_image(path, color_net, char_net, device, debug_dir=None):
    """单张图完整流程，返回结构化结果。"""
    bgr = imread_unicode(path)
    if bgr is None:
        return {'image': path, 'error': '无法读取图片'}

    result = {'image': path, 'plate_no': '', 'color': None, 'color_conf': 0.0,
              'color_probs': {}, 'chars': [], 'n_chars': 0,
              'expected_len': None, 'len_ok': None, 'warnings': []}

    best = weighted_boxes(bgr, color_net, device)
    if best is None:
        result['warnings'].append('未定位到车牌区域')
        return result

    result.update({'box': best['box'], 'color': best['color'],
                   'color_conf': round(best['conf'], 4), 'color_probs': best['probs']})
    result['plate_type'] = COLOR_DESC.get(best['color'], best['color'])

    crop = best['crop']
    norm = normalize_plate(crop)
    mask = char_mask(norm, best['color'])

    expected = EXPECTED_LEN.get(best['color'])
    result['expected_len'] = expected

    # 底色先验直接喂进分割器，由它自己收敛到 7 位或 8 位
    boxes, band = segment_chars(norm, best['color'], expected=expected)

    canvases = [char_to_canvas(mask, b, band) for b in boxes]
    pairs = recognize(char_net, canvases, device)

    result['chars'] = [{'char': c, 'conf': round(p, 4)} for c, p in pairs]
    result['plate_no'] = ''.join(c for c, _ in pairs)
    result['n_chars'] = len(pairs)
    result['len_ok'] = (len(pairs) == expected) if expected else None

    if expected and len(pairs) != expected:
        result['warnings'].append(f'字符数 {len(pairs)} 与底色先验 {expected} 不符，结果可能不可靠')
    if result['color_conf'] < 0.6:
        result['warnings'].append(f'底色置信度偏低（{result["color_conf"]:.2f}），极性判断可能出错')
    low = [c for c, p in pairs if p < 0.5]
    if low:
        result['warnings'].append(f'{len(low)} 个字符置信度低于 0.5')

    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)
        vis = bgr.copy()
        x1, y1, x2, y2 = best['box']
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        stem = os.path.splitext(os.path.basename(path))[0]
        imwrite_unicode(os.path.join(debug_dir, f'{stem}_box.jpg'), vis)
        strip = np.hstack([cv2.cvtColor(cv2.resize(c, (40, 40)), cv2.COLOR_GRAY2BGR)
                           for c in canvases]) if canvases else np.zeros((40, 40, 3), np.uint8)
        imwrite_unicode(os.path.join(debug_dir, f'{stem}_chars.jpg'), strip)

    return result

# -*- coding: utf-8 -*-
"""批量测试：整车场景图 -> 车牌定位 -> 字符分割 -> ModernCharNet 识别。

用法：
    python src/test_external.py                       # 默认跑 src/external_test/scenes
    python src/test_external.py <图片目录>
    python src/test_external.py <图片目录> --limit 10

说明：复用 getplate.py 的定位/分割逻辑（不改算法），只把单张流程改成批量，
      结果写入 external_test/ocr_results.json。无 GUI 弹窗。
"""
import argparse
import json
import os
import sys
import tempfile
import time

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from getplate import imread_unicode, find_card, divide_each_character  # noqa: E402

MATCH = {
    0: '0', 1: '1', 2: '2', 3: '3', 4: '4', 5: '5', 6: '6', 7: '7', 8: '8', 9: '9',
    10: 'A', 11: 'B', 12: 'C', 13: 'D', 14: 'E', 15: 'F', 16: 'G', 17: 'H', 18: 'J',
    19: 'K', 20: 'L', 21: 'M', 22: 'N', 23: 'P', 24: 'Q', 25: 'R', 26: 'S', 27: 'T',
    28: 'U', 29: 'V', 30: 'W', 31: 'X', 32: 'Y', 33: 'Z',
    34: '川', 35: '鄂', 36: '赣', 37: '甘', 38: '贵', 39: '桂',
    40: '黑', 41: '沪', 42: '冀', 43: '津', 44: '京', 45: '吉', 46: '辽', 47: '鲁',
    48: '蒙', 49: '闽', 50: '宁', 51: '青', 52: '琼', 53: '陕', 54: '苏', 55: '晋',
    56: '皖', 57: '湘', 58: '新', 59: '豫', 60: '渝', 61: '粤', 62: '云', 63: '藏', 64: '浙',
}


class ModernCharNet(nn.Module):
    """必须与 main.py 中的定义逐层一致，否则权重加载会报错。"""

    def __init__(self, num_classes=65):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(128, num_classes))

    def forward(self, x):
        x = self.features(x).view(x.size(0), -1)
        return self.classifier(x)


def load_net(device):
    ckpt = os.path.join(BASE_DIR, 'ModernCharNet.pth')
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f'未找到权重 {ckpt}，请先运行 main.py 训练')
    net = ModernCharNet(65).to(device)
    net.load_state_dict(torch.load(ckpt, map_location=device))
    net.eval()
    return net


def make_chars(plate, tmpdir):
    """把分割出的字符按 getplate.py 的方式居中二值化，存成 ImageFolder 结构。"""
    regions = divide_each_character(plate)
    kept = []
    for t, (x0, x1) in enumerate(regions):
        roi = plate[:, max(0, x0):x1, :]
        if roi.shape[1] <= 0:
            continue
        ar = roi.shape[1] / max(roi.shape[0], 1)
        if not (0.3 <= ar <= 1.0):
            continue
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        if np.sum(gray > 125) < gray.size * 0.05:
            continue
        ma, mi = max(gray.shape), min(gray.shape)
        canvas = np.zeros((ma, ma, 3), dtype=np.uint8)
        start = int(ma / 2 - mi / 2)
        for i in range(min(mi, gray.shape[1])):
            for j in range(min(ma, gray.shape[0])):
                if gray[j, i] > 125:
                    canvas[j, start + i] = 255
        small = cv2.resize(canvas, (25, 25))
        d = os.path.join(tmpdir, str(len(kept)))
        os.makedirs(d, exist_ok=True)
        cv2.imencode('.jpg', small)[1].tofile(os.path.join(d, f'{len(kept)}.jpg'))
        kept.append(len(kept))
    return kept


def recognize(net, tmpdir, device):
    if not os.listdir(tmpdir):
        return ''
    tf = transforms.Compose([transforms.Grayscale(), transforms.Resize((20, 20)),
                             transforms.ToTensor()])
    ds = ImageFolder(tmpdir, transform=tf)
    res = ''
    with torch.no_grad():
        for x, _ in DataLoader(ds, batch_size=1):
            pred = net(x.to(device)).argmax(1).cpu().tolist()[0]
            res += MATCH[pred]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('folder', nargs='?',
                    default=os.path.join(os.path.dirname(BASE_DIR), 'data', 'scenes'))
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = load_net(device)
    files = sorted(f for f in os.listdir(args.folder)
                   if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')))
    if args.limit:
        files = files[:args.limit]

    results = []
    print(f'device={device}  images={len(files)}')
    for f in files:
        path = os.path.join(args.folder, f)
        t0 = time.time()
        rec = {'file': f, 'status': 'ok', 'plate': '', 'chars': 0}
        try:
            img = imread_unicode(path)
            if img is None:
                raise ValueError('图片解码失败')
            plate = find_card(img)
            if plate is None or plate.size == 0:
                raise ValueError('车牌定位失败')
            with tempfile.TemporaryDirectory() as tmp:
                n = make_chars(plate, tmp)
                rec['chars'] = n
                if not n:
                    raise ValueError('未分割出字符')
                rec['plate'] = recognize(net, tmp, device)
        except Exception as e:
            rec['status'] = f'error: {e}'
        rec['sec'] = round(time.time() - t0, 2)
        results.append(rec)
        print(f"  {f:45s} -> {rec['plate'] or rec['status']:20s} ({rec['sec']}s)")

    out = os.path.join(os.path.dirname(os.path.abspath(args.folder)), 'ocr_results.json')
    json.dump(results, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    ok = sum(1 for r in results if r['status'] == 'ok')
    print(f'\n完成 {ok}/{len(results)}，结果已写入 {out}')


if __name__ == '__main__':
    main()

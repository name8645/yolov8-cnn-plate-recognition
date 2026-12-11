# -*- coding: utf-8 -*-
"""融合流程的入口：一张图进去，底色 + 车牌号一起出来。

用法：
    python run.py                          # 默认识别 ../src/Car.jpg
    python run.py --image path/to/x.jpg
    python run.py --image path/to/folder    # 批量
    python run.py --image x.jpg --debug     # 额外存定位框和字符条到 out/
"""
import argparse
import glob
import json
import os
import sys

import torch

from config import CHAR_CKPT, COLOR_CKPT, OUT_DIR, REPO
from pipeline import load_char_net, load_color_net, run_image

IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp')


def expand(path):
    """把输入展开成图片路径列表：单文件 / 目录 / 通配符都吃。"""
    if os.path.isfile(path):
        return [path]
    if os.path.isdir(path):
        out = []
        for ext in IMG_EXT:
            out.extend(glob.glob(os.path.join(path, '*' + ext)))
            out.extend(glob.glob(os.path.join(path, '*' + ext.upper())))
        return sorted(set(out))
    hits = sorted(glob.glob(path))
    return hits


def check_weights():
    missing = [p for p in (COLOR_CKPT, CHAR_CKPT) if not os.path.exists(p)]
    if missing:
        print('缺少权重文件：')
        for p in missing:
            print('   ', p)
        print('请先运行：python train_color.py  和  python train_char.py')
        sys.exit(1)


def show(r):
    name = os.path.basename(r['image'])
    if r.get('error'):
        print(f'{name}: [错误] {r["error"]}')
        return
    if not r.get('color'):
        print(f'{name}: [未定位到车牌] ' + '; '.join(r.get('warnings', [])))
        return

    print(f'{name}')
    print(f'   底色      {r["color"]}  ({r.get("plate_type", "")})  置信度 {r["color_conf"]:.3f}')
    print(f'   车牌号    {r.get("plate_no") or "(空)"}   {r["n_chars"]}/{r["expected_len"]} 位')
    if r.get('chars'):
        detail = '  '.join(f'{c["char"]}({c["conf"]:.2f})' for c in r['chars'])
        print(f'   逐字      {detail}')
    if r.get('color_probs'):
        p = r['color_probs']
        print('   概率      ' + '  '.join(f'{k} {v:.3f}' for k, v in p.items()))
    for w in r.get('warnings', []):
        print(f'   ! {w}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--image', default=os.path.join(REPO, 'src', 'Car.jpg'),
                    help='图片路径、目录或通配符')
    ap.add_argument('--debug', action='store_true', help='把定位框与字符条写到 out/')
    ap.add_argument('--json', action='store_true', help='额外输出 JSON')
    ap.add_argument('--device', default=None)
    args = ap.parse_args()

    check_weights()
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))

    color_net = load_color_net(COLOR_CKPT, device)
    char_net = load_char_net(CHAR_CKPT, device)

    files = expand(args.image)
    if not files:
        print(f'没找到图片: {args.image}')
        sys.exit(1)

    debug_dir = OUT_DIR if args.debug else None
    results = [run_image(f, color_net, char_net, device, debug_dir) for f in files]

    for r in results:
        show(r)
        print()

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))

    if args.debug:
        print(f'调试输出已写入: {debug_dir}')


if __name__ == '__main__':
    main()

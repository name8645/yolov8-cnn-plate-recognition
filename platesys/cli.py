# -*- coding: utf-8 -*-
"""统一命令行入口。

    python cli.py recognize --image data/demo/Car.jpg
    python cli.py recognize --image data/scenes --debug
    python cli.py train --stage all
    python cli.py train --stage detect --epochs 40
    python cli.py eval --all
    python cli.py doctor
    python cli.py info
"""
import argparse
import json
import os
import sys
import time

from . import __version__


# ==================== recognize ====================
def cmd_recognize(args):
    from .config import DETECT_CKPT, DEMO_IMAGE
    from .io_utils import list_images
    from .pipeline import PlatePipeline

    pipe = PlatePipeline(device=args.device, use_yolo=not args.no_yolo,
                         use_rectify=not args.no_rectify, use_prior=not args.no_prior)
    if args.verbose:
        print('pipeline:', pipe.status())
        print('detector ckpt:', DETECT_CKPT, os.path.exists(DETECT_CKPT))

    target = args.image or DEMO_IMAGE
    files = list_images(target)
    if not files:
        print(f'没找到图片: {target}')
        return 1

    debug_dir = args.debug_dir or os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), 'runs', 'debug')
    results = []
    t0 = time.time()
    for f in files:
        r = pipe.run(f)
        results.append(r)
        _show(r, args.quiet)
        if args.debug:
            pipe.save_debug(f, r, debug_dir)

    dt = time.time() - t0
    print(f'\n{len(files)} 张  用时 {dt:.2f}s  平均 {dt / max(1, len(files)) * 1000:.0f} ms/张')

    if args.json:
        print(json.dumps([r.to_dict() for r in results], ensure_ascii=False, indent=2))
    if args.csv:
        import csv
        with open(args.csv, 'w', newline='', encoding='utf-8-sig') as fh:
            w = csv.writer(fh)
            w.writerow(['image', 'plate_no', 'color', 'color_conf', 'n_chars',
                        'expected_len', 'len_ok', 'detector', 'quality', 'ms'])
            for r in results:
                w.writerow([os.path.basename(r.image), r.plate_no, r.color,
                            r.color_conf, r.n_chars, r.expected_len, r.len_ok,
                            r.detector, r.quality, round(r.elapsed_ms, 1)])
        print(f'CSV 已写入 {args.csv}')
    if args.debug:
        print(f'调试图已写入 {debug_dir}')
    return 0


def _show(r, quiet=False):
    name = os.path.basename(r.image)
    if r.error:
        print(f'{name}: [错误] {r.error}')
        return
    if not r.color:
        print(f'{name}: [未定位到车牌] ' + '; '.join(r.warnings))
        return
    if quiet:
        print(f'{name}\t{r.plate_no}\t{r.color}')
        return
    print(name)
    print(f'   底色      {r.color}  ({r.plate_type})  置信度 {r.color_conf:.3f}'
          f'   候选来源 {r.detector}   质量分 {r.quality:.3f}')
    print(f'   车牌号    {r.plate_no or "(空)"}   {r.n_chars}/{r.expected_len} 位'
          f'   {r.elapsed_ms:.0f}ms')
    if r.chars:
        print('   逐字      ' + '  '.join(f'{c["char"]}({c["conf"]:.2f})' for c in r.chars))
    if r.color_probs:
        print('   概率      ' + '  '.join(f'{k} {v:.3f}' for k, v in r.color_probs.items()))
    for w in r.warnings:
        print(f'   ! {w}')


# ==================== train ====================
def cmd_train(args):
    from . import train_char, train_color, train_detect
    from .config import CHAR_EPOCHS, COLOR_EPOCHS, DETECT_EPOCHS

    stage = args.stage
    stages = ['color', 'char', 'detect'] if stage == 'all' else [stage]
    # 各阶段默认轮数统一从 config 取，避免 cli 里再写死一份数字、与 config 漂移
    defaults = {'color': COLOR_EPOCHS, 'char': CHAR_EPOCHS, 'detect': DETECT_EPOCHS}
    for s in stages:
        print(f'\n========== 训练 {s} ==========')
        ep = args.epochs or defaults[s]
        if s == 'color':
            train_color.main(['--epochs', str(ep)])
        elif s == 'char':
            train_char.main(['--epochs', str(ep)])
        else:
            argv = ['--epochs', str(ep)]
            if args.rebuild:
                argv.append('--rebuild')
            train_detect.main(argv)
    return 0


# ==================== eval ====================
def cmd_eval(args):
    from . import evaluate
    argv = ['--sample', str(args.sample)]
    if args.no_yolo:
        argv.append('--no-yolo')
    if args.device:
        argv += ['--device', args.device]
    if args.all or not any([args.color, args.detect, args.gt, args.length]):
        argv.append('--all')
    else:
        for k in ('color', 'detect', 'gt', 'length'):
            if getattr(args, k):
                argv.append('--' + k)
    evaluate.main(argv)
    return 0


# ==================== doctor / info ====================
def cmd_doctor(args):
    from . import config as C
    ok = True
    print(f'platesys {__version__}')
    print(f'python   {sys.version.split()[0]}  ({sys.executable})')

    try:
        import torch
        print(f'torch    {torch.__version__}  cuda={torch.cuda.is_available()}'
              + (f'  {torch.cuda.get_device_name(0)}' if torch.cuda.is_available() else ''))
    except Exception as exc:
        ok = False
        print(f'torch    MISSING ({exc})')

    try:
        import ultralytics
        print(f'ultra    {ultralytics.__version__}')
    except Exception:
        print('ultra    MISSING —— YOLO 检测不可用，将自动退化为 HSV 提案')

    print('\n数据目录：')
    for name in ('CHAR_DATA', 'COLOR_DATA', 'SCENES', 'PLATES_EXT'):
        p = getattr(C, name)
        print(f'  {name:<11} {"OK " if os.path.isdir(p) else "缺失"} {p}')

    print('\n权重：')
    for name in ('COLOR_CKPT', 'CHAR_CKPT', 'DETECT_CKPT'):
        p = getattr(C, name)
        size = f'{os.path.getsize(p) / 1e6:.1f}MB' if os.path.exists(p) else '-'
        print(f'  {name:<11} {"OK " if os.path.exists(p) else "缺失"} {size:<8} {p}')

    if os.path.exists(C.DEMO_IMAGE):
        from .pipeline import PlatePipeline
        print('\n冒烟测试（data/demo/Car.jpg，真值 苏E05EV8）：')
        r = PlatePipeline(device=args.device).run(C.DEMO_IMAGE)
        print(f'  预测 {r.plate_no}  底色 {r.color}  {r.elapsed_ms:.0f}ms  '
              f'{"OK" if r.plate_no == "苏E05EV8" else "XX"}')
        ok = ok and r.plate_no == '苏E05EV8'
    return 0 if ok else 1


def cmd_info(args):
    from . import config as C
    print(json.dumps(C.as_dict(), ensure_ascii=False, indent=2))
    return 0


# ==================== 入口 ====================
def build_parser():
    ap = argparse.ArgumentParser(
        prog='cli.py', description='基于 YOLOv8 与 CNN 的三色车牌端到端识别系统')
    ap.add_argument('-v', '--version', action='version', version=__version__)
    sub = ap.add_subparsers(dest='cmd', required=True)

    p = sub.add_parser('recognize', aliases=['run'], help='识别图片（单张/目录/通配符）')
    p.add_argument('--image', '-i', default=None, help='图片路径、目录或通配符')
    p.add_argument('--debug', action='store_true', help='输出定位框/牌面/字符条到 runs/debug')
    p.add_argument('--debug-dir', default=None)
    p.add_argument('--json', action='store_true')
    p.add_argument('--csv', default=None)
    p.add_argument('--device', default=None, help='cpu / cuda')
    p.add_argument('--no-yolo', action='store_true', help='只用 HSV 提案（消融对比）')
    p.add_argument('--no-rectify', action='store_true', help='关闭透视矫正')
    p.add_argument('--no-prior', action='store_true', help='关闭"首位省份"位置先验')
    p.add_argument('--quiet', '-q', action='store_true', help='每行一条，便于脚本解析')
    p.add_argument('--verbose', action='store_true')
    p.set_defaults(func=cmd_recognize)

    p = sub.add_parser('train', help='训练模型')
    p.add_argument('--stage', default='all', choices=['all', 'color', 'char', 'detect'])
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--rebuild', action='store_true', help='detect: 强制重建合成数据集')
    p.set_defaults(func=cmd_train)

    p = sub.add_parser('eval', help='评估')
    p.add_argument('--all', action='store_true')
    p.add_argument('--color', action='store_true')
    p.add_argument('--detect', action='store_true')
    p.add_argument('--gt', action='store_true')
    p.add_argument('--length', action='store_true')
    p.add_argument('--sample', type=int, default=150)
    p.add_argument('--no-yolo', action='store_true')
    p.add_argument('--device', default=None)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser('doctor', help='环境/数据/权重自检')
    p.add_argument('--device', default=None)
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser('info', help='打印当前生效配置')
    p.set_defaults(func=cmd_info)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ONNX 导出：把三个推理模型导出为 ONNX 并用 onnxruntime 校验一致性。

    python export_onnx.py

产物（exports/onnx/）：
    plate_color_net.onnx    底色 CNN，输入 (B,3,80,240) RGB 0~1，输出 (B,3) logits
    modern_char_net.onnx    字符 CNN，输入 (B,1,20,20) 灰度，输出 (B,65) logits
    yolov8n_plate.onnx      YOLOv8n 车牌检测器，输入 (B,3,640,640)，输出检测张量

说明：
- 整条流水线中的 HSV 提案、透视矫正、投影切分与候选重排序是 OpenCV/Numpy 后处理，
  无法做成一个 ONNX 图；本脚本导出的是三个可替换的深度学习子模型。
- ultralytics 导出先写到纯 ASCII 临时目录再复制回来，规避中文路径下 cv2.imread 静默失败。
"""
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from platesys.config import (CHAR_CKPT, COLOR_CKPT, COLOR_H, COLOR_W,  # noqa: E402
                             DETECT_CKPT, CHAR_SIZE)
from platesys.models import PlateColorNet, ModernCharNet, load_char_net, load_color_net  # noqa: E402

OUT = os.path.join(ROOT, 'exports', 'onnx')
os.makedirs(OUT, exist_ok=True)
OPSET = 17
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def check_onnx(path, inputs, torch_out, label):
    """onnx.checker + onnxruntime 推理 + 与 PyTorch 最大绝对误差。"""
    m = onnx.load(path)
    onnx.checker.check_model(m)
    sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    onames = [o.name for o in sess.get_outputs()]
    ort_out = sess.run(onames, {sess.get_inputs()[0].name: inputs})[0]
    diff = float(np.max(np.abs(ort_out - torch_out)))
    print(f'  [{label}] opset={m.opset_import[0].version}  '
          f'out={ort_out.shape}  max_abs_diff={diff:.2e}')
    return {
        'file': os.path.basename(path),
        'size_mb': round(os.path.getsize(path) / 1e6, 2),
        'opset': int(m.opset_import[0].version),
        'input': [i.name + ':' + str(i.shape) for i in sess.get_inputs()],
        'output': [o.name + ':' + str(o.shape) for o in sess.get_outputs()],
        'max_abs_diff_vs_pytorch': round(diff, 8),
    }


def export_color():
    net = load_color_net(COLOR_CKPT, DEVICE).eval()
    dummy = torch.rand(2, 3, COLOR_H, COLOR_W, device=DEVICE)
    with torch.no_grad():
        ref = net(dummy).cpu().numpy()
    path = os.path.join(OUT, 'plate_color_net.onnx')
    torch.onnx.export(
        net, dummy, path,
        dynamo=False,
        input_names=['color_input'], output_names=['color_logits'],
        opset_version=OPSET, dynamic_axes={
            'color_input': {0: 'batch'}, 'color_logits': {0: 'batch'}},
        do_constant_folding=True,
    )
    return check_onnx(path, dummy.cpu().numpy(), ref, '底色 CNN')


def export_char():
    net = load_char_net(CHAR_CKPT, DEVICE).eval()
    dummy = torch.rand(4, 1, CHAR_SIZE, CHAR_SIZE, device=DEVICE)
    with torch.no_grad():
        ref = net(dummy).cpu().numpy()
    path = os.path.join(OUT, 'modern_char_net.onnx')
    torch.onnx.export(
        net, dummy, path,
        dynamo=False,
        input_names=['char_input'], output_names=['char_logits'],
        opset_version=OPSET, dynamic_axes={
            'char_input': {0: 'batch'}, 'char_logits': {0: 'batch'}},
        do_constant_folding=True,
    )
    return check_onnx(path, dummy.cpu().numpy(), ref, '字符 CNN')


def export_yolo():
    from ultralytics import YOLO
    model = YOLO(DETECT_CKPT)
    tmp = tempfile.mkdtemp(prefix='plate_onnx_')
    try:
        exported = model.export(format='onnx', imgsz=640, opset=OPSET,
                                simplify=True, dynamic=False,
                                project=tmp, name='yolov8n_plate')
        path = os.path.join(OUT, 'yolov8n_plate.onnx')
        shutil.copyfile(str(exported), path)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # ultralytics 会在原权重旁顺带写一份同名 .onnx，删掉避免目录冗余
    stray = os.path.join(os.path.dirname(DETECT_CKPT), 'plate_det.onnx')
    if os.path.exists(stray):
        os.remove(stray)

    sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    x = np.random.rand(1, 3, 640, 640).astype(np.float32)
    y = sess.run([o.name for o in sess.get_outputs()],
                 {sess.get_inputs()[0].name: x})[0]
    print(f'  [YOLOv8n] out={y.shape}  max={float(y.max()):.3f}')
    return {
        'file': 'yolov8n_plate.onnx',
        'size_mb': round(os.path.getsize(path) / 1e6, 2),
        'opset': int(onnx.load(path).opset_import[0].version),
        'input': [i.name + ':' + str(i.shape) for i in sess.get_inputs()],
        'output': [o.name + ':' + str(o.shape) for o in sess.get_outputs()],
        'ort_smoke': 'ok',
    }


def main():
    print(f'导出目录：{OUT}\n')
    report = {
        'opset': OPSET,
        'device': str(DEVICE),
        'models': {
            'plate_color_net': export_color(),
            'modern_char_net': export_char(),
            'yolov8n_plate': export_yolo(),
        },
    }
    rp = os.path.join(OUT, 'export_report.json')
    with open(rp, 'w', encoding='utf-8') as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print(f'\n导出报告：{rp}')
    return 0


if __name__ == '__main__':
    sys.exit(main())

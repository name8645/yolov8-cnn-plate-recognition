# -*- coding: utf-8 -*-
"""推理服务封装：Streamlit 页面与 platesys 之间的薄层。

页面只跟这里打交道，不直接 import platesys 的内部模块，原因有三：

1. **sys.path**。Streamlit 执行 `app/main.py` 时 sys.path[0] 是 `app/`，不是项目根，
   `from platesys import ...` 会直接 ModuleNotFoundError。路径修正只在这里做一次。
2. **管线单例**。三个权重（YOLO + 底色 CNN + 字符 CNN）加载一次要 0.7~1s，
   每个页面 rerun 都重建会把界面拖死。用 `st.cache_resource` 按参数缓存。
3. **上传文件解码**。`st.file_uploader` 给的是 bytes，不是路径；platesys 的
   `imread` 走的是中文路径安全实现（numpy + imdecode），这里直接复用同一套思路。
"""
import json
import os
import sys

import cv2
import numpy as np
import streamlit as st

# ---- 路径修正：把项目根加入 sys.path，页面文件不用各自处理 ----
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from platesys import PlatePipeline                      # noqa: E402
from platesys.config import (COLOR_DESC, DEMO_DIR,      # noqa: E402
                             PLATES_EXT, SCENES)

__all__ = [
    'ROOT', 'get_pipeline', 'recognize_bytes', 'recognize_path',
    'decode_image', 'result_row', 'result_rows', 'rows_to_csv',
    'rows_to_json', 'list_samples', 'device_options', 'config_summary',
]


# ==================== 管线 ====================
@st.cache_resource(show_spinner='正在加载模型（YOLO + 底色 CNN + 字符 CNN）…')
def get_pipeline(device=None, use_yolo=True, use_rectify=True, use_prior=True):
    """按参数缓存的管线单例。

    参数是 cache key 的一部分：用户在侧边栏改了开关，Streamlit 会用新参数
    重建一次管线，而不是继续用旧配置。
    """
    return PlatePipeline(device=device, use_yolo=use_yolo,
                         use_rectify=use_rectify, use_prior=use_prior)


def device_options():
    """可选设备：自动 / CPU / CUDA（仅在可用时列出）。"""
    import torch
    opts = ['auto', 'cpu']
    if torch.cuda.is_available():
        opts.append('cuda')
    return opts


# ==================== 图片解码 ====================
def decode_image(data):
    """bytes / 文件路径 -> BGR ndarray。失败返回 None。

    不走 `cv2.imread`：Windows 下 OpenCV 不认中文路径，会静默返回 None。
    """
    if isinstance(data, (bytes, bytearray)):
        buf = np.frombuffer(data, dtype=np.uint8)
    else:
        try:
            buf = np.fromfile(data, dtype=np.uint8)
        except OSError:
            return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


# ==================== 识别 ====================
def recognize_bytes(pipe, data, name='<upload>'):
    """识别上传的文件字节。返回 platesys.pipeline.Result。"""
    bgr = decode_image(data)
    res = pipe.run_bgr(bgr, name=name)
    if res.error is None and not res.plate_no and not res.warnings:
        res.warnings.append('未识别出字符')
    return res


def recognize_path(pipe, path):
    """识别本地图片路径。"""
    res = pipe.run(path)
    if res.error is None and not res.plate_no and not res.warnings:
        res.warnings.append('未识别出字符')
    return res


# ==================== 结果摊平 ====================
def result_row(res):
    """Result -> 一行扁平字典，供表格 / CSV 使用。"""
    return {
        '图片': os.path.basename(str(res.image)),
        '车牌号': res.plate_no or '',
        '底色': res.color or '',
        '底色说明': res.plate_type or '',
        '底色置信度': round(res.color_conf, 4),
        '字符数': res.n_chars,
        '期望位数': res.expected_len if res.expected_len else '',
        '位数符合': '' if res.len_ok is None else bool(res.len_ok),
        '候选来源': res.detector or '',
        '质量分': round(res.quality, 4),
        '耗时ms': round(res.elapsed_ms, 1),
        '告警': '；'.join(res.warnings),
        '错误': res.error or '',
    }


def result_rows(results):
    return [result_row(r) for r in results]


def rows_to_csv(rows):
    """行列表 -> CSV 文本（带 BOM，Excel 直接打开不乱码）。"""
    import csv
    import io
    if not rows:
        return ''
    buf = io.StringIO()
    buf.write('\ufeff')
    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def rows_to_json(rows):
    return json.dumps(rows, ensure_ascii=False, indent=2)


# ==================== 示例图 ====================
def list_samples(limit=40):
    """内置示例图：demo / scenes / plates_ext，按来源分组。"""
    groups = {
        '演示图 (data/demo)': DEMO_DIR,
        '整车场景 (data/scenes)': SCENES,
        '外部整牌 (data/plates_ext)': PLATES_EXT,
    }
    from platesys.io_utils import list_images
    out = []
    for label, d in groups.items():
        if not os.path.isdir(d):
            continue
        files = list_images(d)[:limit]
        for f in files:
            out.append((f'{label} · {os.path.basename(f)}', f))
    return out


# ==================== 配置摘要 ====================
def config_summary():
    """当前生效配置（给系统状态页）。"""
    from platesys import config as C
    return C.as_dict()

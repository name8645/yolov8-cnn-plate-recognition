# -*- coding: utf-8 -*-
"""IO 小工具：中文路径读写、图片枚举、路径展开。

OpenCV 的 imread/imwrite 在 Windows 上不支持含中文的路径——本仓库路径就带中文，
imread 会静默返回 None、imwrite 静默不写文件（不抛异常，最难排查）。
统一走 numpy 字节 + imdecode/imencode 绕过。
"""
import glob
import os

import cv2
import numpy as np

from .config import IMG_EXTS


def imread(path, flags=cv2.IMREAD_COLOR):
    """等价 cv2.imread，支持中文路径；失败返回 None。"""
    try:
        buf = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, flags)


def imwrite(path, img):
    """等价 cv2.imwrite，支持中文路径；返回是否成功。"""
    ext = os.path.splitext(path)[1] or '.jpg'
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    buf.tofile(path)
    return True


def list_images(path):
    """把 单文件 / 目录 / 通配符 统一展开成图片路径列表。"""
    if os.path.isfile(path):
        return [path]
    if os.path.isdir(path):
        out = []
        for ext in IMG_EXTS:
            out.extend(glob.glob(os.path.join(path, '*' + ext)))
            out.extend(glob.glob(os.path.join(path, '*' + ext.upper())))
        return sorted(set(out))
    return sorted(glob.glob(path))


def bgr_to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

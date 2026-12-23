# -*- coding: utf-8 -*-
"""车牌识别 FastAPI 服务。

启动：
    python run_api.py
    uvicorn api.app:app --host 127.0.0.1 --port 8000

接口：
    GET  /health              模型与设备状态
    GET  /info                当前生效配置
    POST /recognize           上传单张图片（multipart/form-data，字段名 file）
    POST /recognize/batch     上传多张图片（字段名 files）
    POST /recognize/base64    JSON {"image_b64": "...", "filename": "car.jpg"}
    POST /recognize/path      服务端路径（仅限项目 data/ 目录内）

所有接口只调用 platesys 的公开接口，不改动 platesys 源码。
"""
import base64
import os
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from .deps import ROOT, PlatePipeline, Result
from .schemas import BatchResponse, CharItem, HealthResponse, RecognizeResponse

pipeline: PlatePipeline | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """服务启动时加载一次模型，关闭时释放。"""
    global pipeline
    pipeline = PlatePipeline(device=None, use_yolo=True,
                             use_rectify=True, use_prior=True)
    yield
    pipeline = None


app = FastAPI(title='车牌识别服务', version='1.0.0', lifespan=lifespan)


def _bgr_from_bytes(data: bytes):
    """bytes -> BGR ndarray。走 imdecode 绕开 Windows 中文路径问题。"""
    buf = np.frombuffer(data, dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _to_response(res: Result, filename: str) -> RecognizeResponse:
    return RecognizeResponse(
        filename=filename,
        plate_no=res.plate_no,
        color=res.color,
        plate_type=res.plate_type,
        color_conf=res.color_conf,
        color_probs=res.color_probs,
        chars=[CharItem(char=c['char'], conf=c['conf']) for c in res.chars],
        n_chars=res.n_chars,
        expected_len=res.expected_len,
        len_ok=res.len_ok,
        detector=res.detector,
        box=list(res.box) if res.box else None,
        quality=res.quality,
        elapsed_ms=round(res.elapsed_ms, 2),
        warnings=res.warnings,
        error=res.error,
    )


def _recognize_bytes(data: bytes, filename: str) -> RecognizeResponse:
    if pipeline is None:
        raise HTTPException(status_code=503, detail='模型未就绪')
    bgr = _bgr_from_bytes(data)
    if bgr is None:
        raise HTTPException(status_code=400, detail=f'无法解码图片：{filename}')
    res = pipeline.run_bgr(bgr, name=filename)
    if res.error is None and not res.plate_no and not res.warnings:
        res.warnings.append('未识别出字符')
    return _to_response(res, filename)


@app.get('/', tags=['说明'])
def root():
    return {
        'service': '车牌识别服务 (platesys 2.0.0)',
        'docs': '/docs',
        'health': '/health',
        'endpoints': ['POST /recognize', 'POST /recognize/batch',
                      'POST /recognize/base64', 'POST /recognize/path'],
    }


@app.get('/health', response_model=HealthResponse, tags=['状态'])
def health():
    if pipeline is None:
        raise HTTPException(status_code=503, detail='模型未就绪')
    s = pipeline.status()
    return HealthResponse(status='ok', **s)


@app.get('/info', tags=['状态'])
def info():
    from platesys import config as C
    return C.as_dict()


@app.post('/recognize', response_model=RecognizeResponse, tags=['识别'])
async def recognize(file: UploadFile = File(..., description='单张图片')):
    data = await file.read()
    return _recognize_bytes(data, file.filename or 'upload')


@app.post('/recognize/batch', response_model=BatchResponse, tags=['识别'])
async def recognize_batch(files: list[UploadFile] = File(..., description='多张图片')):
    out = []
    for f in files:
        data = await f.read()
        bgr = _bgr_from_bytes(data)
        if bgr is None:
            out.append(RecognizeResponse(filename=f.filename or 'upload',
                                         plate_no='', error='无法解码图片'))
        else:
            res = pipeline.run_bgr(bgr, name=f.filename or 'upload')
            out.append(_to_response(res, f.filename or 'upload'))
    return BatchResponse(total=len(out), results=out)


class Base64Request(BaseModel):
    image_b64: str
    filename: str = 'image.jpg'


class PathRequest(BaseModel):
    path: str


@app.post('/recognize/base64', response_model=RecognizeResponse, tags=['识别'])
def recognize_base64(req: Base64Request):
    try:
        data = base64.b64decode(req.image_b64, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f'base64 解码失败：{exc}') from exc
    return _recognize_bytes(data, req.filename)


@app.post('/recognize/path', response_model=RecognizeResponse, tags=['识别'])
def recognize_path(req: PathRequest):
    """服务端路径识别。限制在 data/ 内，避免任意文件读取。"""
    from platesys.io_utils import imread
    p = req.path if os.path.isabs(req.path) else os.path.join(ROOT, req.path)
    p = os.path.abspath(p)
    data_dir = os.path.abspath(os.path.join(ROOT, 'data'))
    if not (p == data_dir or p.startswith(data_dir + os.sep)):
        raise HTTPException(status_code=403, detail='仅允许访问项目 data/ 目录内的图片')
    if not os.path.isfile(p):
        raise HTTPException(status_code=404, detail=f'文件不存在：{p}')
    bgr = imread(p)
    if bgr is None:
        raise HTTPException(status_code=400, detail=f'无法解码图片：{p}')
    res = pipeline.run_bgr(bgr, name=os.path.basename(p))
    return _to_response(res, os.path.basename(p))

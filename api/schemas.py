# -*- coding: utf-8 -*-
"""FastAPI 请求/响应模型。字段与 platesys.pipeline.Result.to_dict() 对齐。"""
from typing import Dict, List, Optional

from pydantic import BaseModel


class CharItem(BaseModel):
    char: str
    conf: float


class RecognizeResponse(BaseModel):
    filename: str
    plate_no: str
    color: Optional[str] = None
    plate_type: str = ''
    color_conf: float = 0.0
    color_probs: Dict[str, float] = {}
    chars: List[CharItem] = []
    n_chars: int = 0
    expected_len: Optional[int] = None
    len_ok: Optional[bool] = None
    detector: Optional[str] = None
    box: Optional[List[int]] = None
    quality: float = 0.0
    elapsed_ms: float = 0.0
    warnings: List[str] = []
    error: Optional[str] = None


class BatchResponse(BaseModel):
    total: int
    results: List[RecognizeResponse]


class HealthResponse(BaseModel):
    status: str
    device: str
    yolo: str
    color_net: str
    char_net: str
    rectify: bool

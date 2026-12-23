# -*- coding: utf-8 -*-
"""路径修正与管线依赖。

与 Streamlit 前端同理：uvicorn 加载 `api.app:app` 时 sys.path[0] 取决于启动方式，
这里统一把项目根插进 sys.path，保证 `from platesys import ...` 永远可用。
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from platesys import PlatePipeline  # noqa: E402
from platesys.pipeline import Result  # noqa: E402

__all__ = ['ROOT', 'PlatePipeline', 'Result']

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""车牌识别统一入口（薄包装，真正的实现都在 platesys/cli.py）。

    python cli.py recognize --image data/demo/Car.jpg
    python cli.py train --stage all
    python cli.py eval --all
    python cli.py doctor
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from platesys.cli import main  # noqa: E402

if __name__ == '__main__':
    sys.exit(main())

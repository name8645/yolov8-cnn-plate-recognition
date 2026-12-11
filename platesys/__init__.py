# -*- coding: utf-8 -*-
"""platesys —— 蓝牌 / 绿牌 / 黄牌车牌识别统一实现。

一套代码、一份配置、一个入口，覆盖：

    检测（YOLO 优先，HSV 兜底）
      -> 底色分类（CNN，3 类）
      -> 字符切分（极性由底色决定，位数先验收敛）
      -> 字符识别（CNN，65 类）
      -> 候选重排序（端到端质量分）

对外只有两个东西：
    from platesys import PlatePipeline      # 推理
    python cli.py ...                        # 命令行
"""
__version__ = '2.0.0'

from .pipeline import PlatePipeline, Result  # noqa: F401

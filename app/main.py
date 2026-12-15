# -*- coding: utf-8 -*-
"""Streamlit 首页：系统概览与快速开始。

首页刻意**不加载模型**——点进来就能看到结构说明和环境状态，
真正要跑推理时再进「单图识别」页触发加载。
"""
import os
import sys

# Streamlit 执行本文件时 sys.path[0] 是 app/，项目根要手动补上，
# 否则 `from app import ...` 和 `from platesys import ...` 都会 ModuleNotFoundError。
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st  # noqa: E402

from app import service  # noqa: E402

st.set_page_config(page_title='车牌识别系统', page_icon='🚗', layout='wide')

st.title('🚗 车牌识别系统')
st.caption('YOLOv8 检测 + CNN 底色分类 + CNN 字符识别 · 蓝 / 绿 / 黄三色车牌端到端')

st.markdown("""
本页是前端服务的入口。左侧导航有三个页面：

| 页面 | 用途 |
|---|---|
| **单图识别** | 上传一张图或选内置示例，输出车牌号、底色、定位框、逐字置信度 |
| **批量识别** | 一次跑多张或整个目录，汇总表格，可导出 CSV / JSON |
| **大模型解读** | 把识别结果结构化后交给 LLM 做业务解读（归属/类型/可信度），支持云端 / Ollama / 规则兜底 |
| **系统状态** | 依赖版本、权重与数据自检、冒烟测试（内置真值 `苏E05EV8`） |
""")

# ==================== 环境快照（不加载模型） ====================
st.subheader('环境快照')

col1, col2 = st.columns(2)

with col1:
    st.markdown('**依赖版本**')
    rows = []
    for mod_name, label in (('torch', 'PyTorch'), ('torchvision', 'TorchVision'),
                            ('cv2', 'OpenCV'), ('numpy', 'NumPy'),
                            ('PIL', 'Pillow'), ('ultralytics', 'Ultralytics'),
                            ('streamlit', 'Streamlit')):
        try:
            mod = __import__(mod_name)
            ver = getattr(mod, '__version__', '?')
        except Exception:
            ver = '未安装'
        rows.append({'组件': label, '版本': ver})
    st.table(rows)

with col2:
    st.markdown('**权重文件**')
    from platesys import config as C
    wrows = []
    for name, path in (('底色 CNN', C.COLOR_CKPT), ('字符 CNN', C.CHAR_CKPT),
                       ('YOLO 检测', C.DETECT_CKPT), ('YOLO 骨干', C.DETECT_BASE)):
        if os.path.exists(path):
            size = f'{os.path.getsize(path) / 1e6:.1f} MB'
            ok = '✅'
        else:
            size = '-'
            ok = '❌'
        wrows.append({'权重': name, '状态': ok, '大小': size,
                      '文件': os.path.basename(path)})
    st.table(wrows)

# ==================== 快速开始 ====================
st.subheader('启动方式')

st.markdown('在 PyCharm 终端（项目根目录）执行任意一条：')
st.code('python run_app.py                          # 默认 http://localhost:8501\n'
        'python run_app.py --server.port 8600       # 换端口\n'
        'python run_app.py --server.headless true   # 不弹浏览器\n'
        'streamlit run app/main.py                  # 等价写法', language='bash')

st.info('首次进入识别页会加载三个权重，约 1 秒；之后同一参数下复用缓存，不再重复加载。')

# ==================== 已知局限 ====================
with st.expander('识别结果的已知局限（务必先读）'):
    st.markdown("""
- 检测指标的真实样本只有 6 张，且混在训练集里，**训练外证据仅 `data/demo/Car.jpg` 一张**。
- `Car.jpg` 上 YOLO 置信度只有 0.54 且框住下半幅，结果靠 HSV 候选胜出——界面会给出告警。
- `data/scenes` 的 CCPD 模糊 / 挑战图无车牌号标注，字符准确率**无法定量评估**，实际有相当比例错字。
- 纯投影切分在字符粘连、严重透视、大角度旋转时切不准。
- 底色只覆盖蓝 / 绿 / 黄，不含黄绿双拼、白牌、黑牌、使领馆牌。
- 两行排版示意图（宽高比约 2.0）任何分割算法都读不对，输出不可信。

完整说明见项目 `README.md` 与 `docs/改造说明.md`。
""")

st.caption(f'项目根目录：`{service.ROOT}`')

# -*- coding: utf-8 -*-
"""系统状态：依赖、数据、权重自检 + 冒烟测试 + 当前生效配置。"""
import os
import sys

# 见 app/main.py 顶部的说明：每个页面都是独立脚本，路径修正不能省。
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st  # noqa: E402

from app import service  # noqa: E402

st.set_page_config(page_title='系统状态 · 车牌识别', page_icon='🩺', layout='wide')

st.title('🩺 系统状态')

# ==================== 依赖 ====================
st.subheader('依赖与运行环境')

rows = []
for mod_name, label in (('torch', 'PyTorch'), ('torchvision', 'TorchVision'),
                        ('cv2', 'OpenCV'), ('numpy', 'NumPy'), ('PIL', 'Pillow'),
                        ('ultralytics', 'Ultralytics'), ('pandas', 'Pandas'),
                        ('streamlit', 'Streamlit')):
    try:
        mod = __import__(mod_name)
        ver = getattr(mod, '__version__', '?')
        ok = '✅'
    except Exception as exc:
        ver = f'未安装（{exc}）'
        ok = '❌'
    rows.append({'组件': label, '状态': ok, '版本': ver})

col1, col2 = st.columns([2, 1])
with col1:
    st.table(rows)
with col2:
    st.markdown('**运行环境**')
    st.markdown(f'- Python `{sys.version.split()[0]}`')
    st.markdown(f'- 解释器 `{sys.executable}`')
    try:
        import torch
        if torch.cuda.is_available():
            st.success(f'CUDA 可用：{torch.cuda.get_device_name(0)}')
        else:
            st.info('CUDA 不可用，将使用 CPU 推理。')
    except Exception:
        st.warning('torch 未安装，无法检测 CUDA。')

# ==================== 数据与权重 ====================
st.subheader('数据与权重')
from platesys import config as C  # noqa: E402

drows = []
for name, path in (('字符数据', C.CHAR_DATA), ('底色数据', C.COLOR_DATA),
                   ('整车场景', C.SCENES), ('外部整牌', C.PLATES_EXT),
                   ('演示图', C.DEMO_DIR), ('标注清单', C.MANIFESTS)):
    drows.append({'项': name, '状态': '✅' if os.path.isdir(path) else '❌',
                  '路径': path})
st.table(drows)

wrows = []
for name, path in (('底色 CNN', C.COLOR_CKPT), ('字符 CNN', C.CHAR_CKPT),
                   ('YOLO 检测', C.DETECT_CKPT), ('YOLO 骨干', C.DETECT_BASE)):
    exists = os.path.exists(path)
    wrows.append({'权重': name, '状态': '✅' if exists else '❌',
                  '大小': f'{os.path.getsize(path) / 1e6:.1f} MB' if exists else '-',
                  '路径': path})
st.table(wrows)

if not os.path.exists(C.CHAR_CKPT):
    st.error('字符 CNN 权重缺失，识别不可用。')
if not os.path.exists(C.DETECT_CKPT):
    st.warning('YOLO 检测权重缺失，将自动退化为 HSV 提案，定位精度下降。')

# ==================== 冒烟测试 ====================
st.subheader('冒烟测试')
st.caption('用 `data/demo/Car.jpg` 跑一遍端到端，真值为 `苏E05EV8`。')

dev = st.selectbox('推理设备', service.device_options(), index=0, key='smoke_dev')

if st.button('运行冒烟测试', type='primary'):
    if not os.path.exists(C.DEMO_IMAGE):
        st.error(f'演示图不存在：{C.DEMO_IMAGE}')
    else:
        pipe = service.get_pipeline(device=None if dev == 'auto' else dev)
        res = service.recognize_path(pipe, C.DEMO_IMAGE)
        st.session_state['smoke'] = res
        st.session_state['smoke_status'] = pipe.status()

res = st.session_state.get('smoke')
if res is not None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('预测车牌号', res.plate_no or '(空)')
    c2.metric('底色', res.color or '-')
    c3.metric('耗时', f'{res.elapsed_ms:.0f} ms')
    c4.metric('与真值一致', '✅ 是' if res.plate_no == '苏E05EV8' else '❌ 否')
    for w in res.warnings:
        st.warning(w)
    st.caption('管线状态：' + str(st.session_state.get('smoke_status')))

# ==================== 配置 ====================
with st.expander('当前生效配置（platesys/config.py）'):
    st.json(service.config_summary())

st.caption(f'项目根目录：`{service.ROOT}`')

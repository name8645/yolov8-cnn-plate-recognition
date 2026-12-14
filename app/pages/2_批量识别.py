# -*- coding: utf-8 -*-
"""批量识别：多张上传 / 内置目录 / 自定义目录，汇总表格 + 导出。"""
import os
import sys

# 见 app/main.py 顶部的说明：每个页面都是独立脚本，路径修正不能省。
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app import service, sidebar, viz  # noqa: E402
from platesys.config import (COLOR_DATA, DEMO_DIR, PLATES_EXT,  # noqa: E402
                             SCENES)

st.set_page_config(page_title='批量识别 · 车牌识别', page_icon='📦', layout='wide')

st.title('📦 批量识别')

opts = sidebar.render_settings()

# ==================== 输入源 ====================
source = st.radio('输入来源', ['上传多张', '内置目录', '自定义目录'], horizontal=True)

items = []          # [(显示名, 载荷)]；载荷是 bytes 或路径

if source == '上传多张':
    ups = st.file_uploader('选择多张图片', type=['jpg', 'jpeg', 'png', 'bmp', 'webp'],
                           accept_multiple_files=True)
    if ups:
        items = [(u.name, u.getvalue()) for u in ups]

elif source == '内置目录':
    dirs = {
        '整车场景 data/scenes（31 张，无车牌号标注）': SCENES,
        '外部整牌 data/plates_ext（13 张）': PLATES_EXT,
        '整牌裁剪 data/plates_color（300 张）': COLOR_DATA,
        '演示图 data/demo': DEMO_DIR,
    }
    label = st.selectbox('选择目录', list(dirs.keys()))
    from platesys.io_utils import list_images
    items = [(os.path.basename(p), p) for p in list_images(dirs[label])]

else:
    raw = st.text_input('目录路径（绝对或相对项目根）', value=os.path.join('data', 'scenes'))
    path = raw if os.path.isabs(raw) else os.path.join(service.ROOT, raw)
    if raw.strip():
        if not os.path.isdir(path):
            st.warning(f'目录不存在：{path}')
        else:
            from platesys.io_utils import list_images
            items = [(os.path.basename(p), p) for p in list_images(path)]

limit = st.slider('最多处理张数', min_value=1, max_value=500,
                  value=min(50, max(1, len(items) or 50)))
items = items[:limit]

st.caption(f'待处理：{len(items)} 张')

# ==================== 执行 ====================
if st.button('开始批量识别', type='primary', disabled=(not items)):
    pipe = service.get_pipeline(**opts)
    sidebar.render_status(pipe)

    bar = st.progress(0.0, text='准备中…')
    results = []
    for i, (label, payload) in enumerate(items, 1):
        if isinstance(payload, (bytes, bytearray)):
            res = service.recognize_bytes(pipe, payload, name=label)
        else:
            res = service.recognize_path(pipe, payload)
        results.append(res)
        bar.progress(i / len(items), text=f'{i}/{len(items)}  {label}')
    bar.empty()

    st.session_state['batch'] = results
    st.session_state['batch_items'] = items

results = st.session_state.get('batch')
if not results:
    st.info('选好来源，点「开始批量识别」。')
    st.stop()

st.divider()

# ==================== 汇总 ====================
rows = service.result_rows(results)
df = pd.DataFrame(rows)

located = sum(1 for r in results if r.color)
len_ok = sum(1 for r in results if r.len_ok is True)
len_known = sum(1 for r in results if r.len_ok is not None)
avg_ms = sum(r.elapsed_ms for r in results) / max(1, len(results))

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric('总数', len(results))
c2.metric('定位成功', f'{located} / {len(results)}')
c3.metric('位数符合', f'{len_ok} / {len_known}' if len_known else '-')
c4.metric('平均耗时', f'{avg_ms:.0f} ms')
c5.metric('总耗时', f'{sum(r.elapsed_ms for r in results) / 1000:.1f} s')

st.markdown('#### 结果表')
st.dataframe(df, width='stretch', hide_index=True)

c1, c2 = st.columns(2)
with c1:
    st.download_button('下载 CSV', data=service.rows_to_csv(rows),
                       file_name='batch_result.csv', mime='text/csv')
with c2:
    st.download_button('下载 JSON', data=service.rows_to_json(rows),
                       file_name='batch_result.json', mime='application/json')

# ==================== 单张详情 ====================
st.divider()
st.markdown('#### 查看单张详情')
names = [r[0] for r in st.session_state.get('batch_items', [])]
if names:
    sel = st.selectbox('选择图片', names)
    idx = names.index(sel)
    res = results[idx]
    payload = st.session_state['batch_items'][idx][1]
    bgr = service.decode_image(payload)

    left, right = st.columns([3, 2], gap='large')
    with left:
        img = viz.draw_result(bgr, res)
        if img is not None:
            st.image(img, width='stretch')
    with right:
        if res.error:
            st.error(res.error)
        elif not res.color:
            st.warning('未定位到车牌。' + ('；'.join(res.warnings) or ''))
        else:
            st.markdown(f'## `{res.plate_no or "(空)"}`')
            st.markdown(f'- 底色：{viz.COLOR_LABEL.get(res.color, res.color)}'
                        f'（{res.color_conf:.3f}）')
            st.markdown(f'- 字符数：{res.n_chars} / {res.expected_len or "-"}')
            st.markdown(f'- 候选来源：{(res.detector or "-").upper()}'
                        f'　质量分：{res.quality:.3f}')
            if res.chars:
                st.markdown('**逐字**　' + '　'.join(
                    f'{c["char"]}({c["conf"]:.2f})' for c in res.chars))
            for w in res.warnings:
                st.warning(w)

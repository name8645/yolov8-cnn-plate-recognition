# -*- coding: utf-8 -*-
"""单图识别：上传 / 内置示例 / 本地路径，输出完整结果与可视化。"""
import os
import sys

# 见 app/main.py 顶部的说明：每个页面都是独立脚本，路径修正不能省。
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st  # noqa: E402

from app import service, sidebar, viz  # noqa: E402

st.set_page_config(page_title='单图识别 · 车牌识别', page_icon='🔍', layout='wide')

st.title('🔍 单图识别')

opts = sidebar.render_settings()

# ==================== 输入源 ====================
source = st.radio('输入来源', ['上传图片', '内置示例', '本地路径'], horizontal=True)

bgr = None
name = ''

if source == '上传图片':
    up = st.file_uploader('选择一张图片', type=['jpg', 'jpeg', 'png', 'bmp', 'webp'])
    if up is not None:
        bgr = service.decode_image(up.getvalue())
        name = up.name
        if bgr is None:
            st.error('无法解码该图片，请换一张。')

elif source == '内置示例':
    samples = service.list_samples()
    if not samples:
        st.warning('没找到内置示例图，检查 data/ 目录是否完整。')
    else:
        label = st.selectbox('选择示例图', [s[0] for s in samples])
        path = dict(samples)[label]
        bgr = service.decode_image(path)
        name = os.path.basename(path)
        if bgr is None:
            st.error(f'无法读取：{path}')

else:
    default = os.path.join('data', 'demo', 'Car.jpg')
    raw = st.text_input('图片路径（绝对或相对项目根）', value=default)
    path = raw if os.path.isabs(raw) else os.path.join(service.ROOT, raw)
    if raw.strip():
        if not os.path.exists(path):
            st.warning(f'文件不存在：{path}')
        else:
            bgr = service.decode_image(path)
            name = os.path.basename(path)
            if bgr is None:
                st.error('无法解码该图片（OpenCV 读不出的格式）。')

# ==================== 识别 ====================
run = st.button('开始识别', type='primary', disabled=(bgr is None))

if run:
    pipe = service.get_pipeline(**opts)
    res = pipe.run_bgr(bgr, name=name)
    if res.error is None and not res.plate_no and not res.warnings:
        res.warnings.append('未识别出字符')
    st.session_state['res'] = res
    st.session_state['bgr'] = bgr
    st.session_state['name'] = name
    sidebar.render_status(pipe)

res = st.session_state.get('res')
if res is None:
    st.info('选一张图，点「开始识别」。')
    st.stop()

bgr = st.session_state.get('bgr')
st.divider()

# ==================== 结果 ====================
left, right = st.columns([3, 2], gap='large')

with left:
    st.markdown('#### 定位结果')
    vis_img = viz.draw_result(bgr, res)
    if vis_img is not None:
        st.image(vis_img, width='stretch')
    else:
        st.warning('没有可显示的原图。')

with right:
    st.markdown('#### 识别结果')
    if res.error:
        st.error(f'识别失败：{res.error}')
    elif not res.color:
        st.warning('未定位到车牌区域。' + ('；'.join(res.warnings) or ''))
    else:
        st.markdown(f'## `{res.plate_no or "(空)"}`')
        c1, c2, c3 = st.columns(3)
        c1.metric('底色', viz.COLOR_LABEL.get(res.color, res.color or '-'))
        c2.metric('底色置信度', f'{res.color_conf:.3f}')
        c3.metric('耗时', f'{res.elapsed_ms:.0f} ms')

        c4, c5, c6 = st.columns(3)
        c4.metric('字符数', f'{res.n_chars} / {res.expected_len or "-"}')
        c5.metric('候选来源', (res.detector or '-').upper())
        c6.metric('质量分', f'{res.quality:.3f}')

        st.caption(f'底色说明：{res.plate_type}')
        if res.len_ok is False:
            st.warning(f'字符数 {res.n_chars} 与底色先验 {res.expected_len} 不符，结果可能不可靠。')

        st.markdown('**底色概率**')
        for label, p in viz.color_prob_items(res):
            st.progress(min(1.0, max(0.0, p)), text=f'{label}  {p:.3f}')

        for w in res.warnings:
            st.warning(w)

# ==================== 中间产物 ====================
if res.color:
    st.divider()
    st.markdown('#### 中间产物（检查分割是否切对）')
    c1, c2 = st.columns(2)
    with c1:
        crop = viz.plate_crop(res)
        if crop is not None:
            st.markdown('**透视矫正后的牌面**')
            st.image(crop, width='stretch')
        else:
            st.caption('无牌面图。')
    with c2:
        strip = viz.char_strip(res)
        if strip is not None:
            st.markdown('**切分出的字符条**')
            st.image(strip, width='stretch')
        else:
            st.caption('无字符条。')

    st.markdown('**逐字置信度**')
    cells = viz.char_gray_cells(res)
    if res.chars:
        cols = st.columns(len(res.chars))
        for i, ch in enumerate(res.chars):
            with cols[i]:
                if i < len(cells):
                    st.image(cells[i], width='stretch')
                low = ch['conf'] < 0.5
                st.markdown(
                    f"<div style='text-align:center;font-size:20px;font-weight:600'>"
                    f"{ch['char']}</div>"
                    f"<div style='text-align:center;color:{'#c0392b' if low else '#555'}'>"
                    f"{ch['conf']:.2f}</div>",
                    unsafe_allow_html=True,
                )
    else:
        st.caption('没有切出字符。')

# ==================== 导出 ====================
st.divider()
row = service.result_row(res)
c1, c2 = st.columns(2)
with c1:
    st.download_button('下载 JSON', data=service.rows_to_json([row]),
                       file_name=f'{os.path.splitext(row["图片"])[0] or "result"}.json',
                       mime='application/json')
with c2:
    st.download_button('下载 CSV', data=service.rows_to_csv([row]),
                       file_name=f'{os.path.splitext(row["图片"])[0] or "result"}.csv',
                       mime='text/csv')

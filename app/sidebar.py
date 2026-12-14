# -*- coding: utf-8 -*-
"""多页共享的侧边栏：推理参数 + 模型状态。

三个页面都要同一套开关，拆成组件避免各写一遍导致默认值漂移。
参数改变会让 `service.get_pipeline` 的 cache key 变化，Streamlit 自动重建管线。
"""
import streamlit as st

from . import service


def render_settings(title='识别参数'):
    """渲染参数面板，返回可直接传给 get_pipeline 的关键字字典。"""
    with st.sidebar:
        st.markdown(f'### {title}')

        dev = st.selectbox('推理设备', service.device_options(), index=0,
                           help='auto：有 NVIDIA 显卡时自动用 CUDA，否则 CPU')
        device = None if dev == 'auto' else dev

        use_yolo = st.checkbox('启用 YOLO 检测', value=True,
                               help='关闭后只用 HSV 颜色掩码提案，用于消融对比')
        use_rectify = st.checkbox('四角点透视矫正', value=True,
                                  help='关闭后直接按外接矩形裁剪，不做摆正')
        use_prior = st.checkbox('首位省份位置先验', value=True,
                                help='强制第 1 位在 31 个省份简称中取值')

        st.divider()
        st.caption('参数变化会自动重建管线（首次加载约 1 秒）。')

    return dict(device=device, use_yolo=use_yolo,
                use_rectify=use_rectify, use_prior=use_prior)


def render_status(pipe):
    """在侧边栏显示当前管线的实际状态（不是用户勾选值）。"""
    with st.sidebar:
        st.markdown('### 管线状态')
        s = pipe.status()
        st.markdown(
            f'- 设备：`{s["device"]}`\n'
            f'- YOLO：`{s["yolo"]}`\n'
            f'- 底色 CNN：`{s["color_net"]}`\n'
            f'- 字符 CNN：`{s["char_net"]}`\n'
            f'- 透视矫正：`{"on" if s["rectify"] else "off"}`'
        )
        if s['char_net'] != 'ok':
            st.error('字符 CNN 权重缺失，识别不可用。检查 weights/char_net.pth')
        elif s['color_net'] != 'ok':
            st.warning('底色 CNN 权重缺失，已退回 HSV 规则判色，精度下降。')


def render_result_card(res):
    """单条结果的通用展示：告警 + 关键指标。页面可在外层补充图像。"""
    if res.error:
        st.error(f'识别失败：{res.error}')
        return
    if not res.color:
        st.warning('未定位到车牌区域。' + ('；'.join(res.warnings) or ''))
        return
    for w in res.warnings:
        st.warning(w)

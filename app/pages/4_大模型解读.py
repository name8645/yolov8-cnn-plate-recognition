# -*- coding: utf-8 -*-
"""大模型解读：识别结果 -> 结构化 JSON -> LLM -> 业务解读。

演示重点不是"接了个大模型"，而是把整条调用链路摊开给人看：
    车牌图像 → platesys 识别 → 精简 JSON → Prompt 模板 → 后端(云/Ollama/规则) → 解读文本

识别结果来自：① 复用「单图识别」页的会话结果；② 本页直接上传图片现识别。
没有云端 Key、没装 Ollama 时自动落到规则模式，demo 永远能跑。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st  # noqa: E402

from app import llm, service, sidebar  # noqa: E402

st.set_page_config(page_title='大模型解读 · 车牌识别', page_icon='🤖', layout='wide')

st.title('🤖 大模型解读')
st.caption('车牌识别结果的结构化解读 · 云端 API / 本地 Ollama / 规则兜底 可切换')

# ==================== 侧边栏：后端与任务 ====================
with st.sidebar:
    st.markdown('### 解读设置')

    status = llm.backend_status()
    opts = ['auto（自动降级）', 'cloud（云端 API）',
            'ollama（本地模型）', 'rule（规则兜底）']
    choice = st.radio('后端', opts, index=0,
                      help='auto：云端 Key 可用则用云端，否则找本机 Ollama，都没有用规则')
    backend = {
        'auto（自动降级）': 'auto', 'cloud（云端 API）': 'cloud',
        'ollama（本地模型）': 'ollama', 'rule（规则兜底）': 'rule',
    }[choice]

    task_labels = {
        'interpret': '综合解读（归属/类型/可信度）',
        'confidence': '可信度专项分析',
        'summary': '巡检报告摘要',
        'chat': '自由问答',
    }
    task = st.selectbox('解读任务', list(task_labels.values()), index=0)
    task_key = [k for k, v in task_labels.items() if v == task][0]

    st.divider()
    st.markdown('**后端可用性**')
    st.markdown(
        f'- 云端 API：`{"可用" if status["cloud"] else "未配置 Key"}` '
        f'（模型 `{status["cloud_model"]}`）\n'
        f'- 本地 Ollama：`{"可用" if status["ollama"] else "未运行"}` '
        f'（模型 `{status["ollama_model"]}`）\n'
        f'- 规则兜底：`始终可用`'
    )
    if not status['cloud']:
        st.caption('配置环境变量 DEEPSEEK_API_KEY 即可切到云端；'
                   '或在 Prompt 里填自己的 Key（不写死在代码中）。')
    st.divider()

# ==================== 输入源 ====================
st.markdown('#### ① 选择识别结果')
source = st.radio('来源', ['复用「单图识别」的结果', '本页上传图片识别'], horizontal=True)

res = None
if source == '复用「单图识别」的结果':
    res = st.session_state.get('res')
    if res is None:
        st.info('还没有识别结果。去「单图识别」页跑一张，或改用「本页上传图片识别」。')
    else:
        st.success(f'已载入：{os.path.basename(str(res.image)) or "上传图片"} → '
                   f'`{res.plate_no or "(空)"}`')
else:
    up = st.file_uploader('上传一张车牌图片', type=['jpg', 'jpeg', 'png', 'bmp', 'webp'])
    if up is not None:
        if st.button('识别这张图', type='primary'):
            with st.spinner('正在识别…'):
                pipe = service.get_pipeline(**sidebar.render_settings())
                bgr = service.decode_image(up.getvalue())
                res = pipe.run_bgr(bgr, name=up.name)
                st.session_state['res'] = res
            st.success(f'识别完成：`{res.plate_no or "(空)"}`')

# 追问框（仅自由问答任务显示）
question = ''
if task_key == 'chat':
    question = st.text_input('你的问题', placeholder='例如：这个结果可信吗？低置信字符是哪个？')

run = st.button('生成解读', type='primary', disabled=(res is None))

if not run or res is None:
    st.stop()

# ==================== 调用解读 ====================
with st.spinner('正在解读…'):
    out = llm.interpret(res, task=task_key, backend=backend, question=question)

st.divider()

# ==================== 展示：识别结果 + 解读 ====================
left, right = st.columns([1, 1], gap='large')

with left:
    st.markdown('#### ② 结构化识别结果')
    st.json(out['payload'], expanded=False)
    st.caption('上游 platesys 输出，已剔除图像与调试字段。')

with right:
    st.markdown('#### ③ 模型解读')
    badge = out['backend']
    if badge.startswith('rule'):
        st.info(f'后端：`{badge}`')
    else:
        st.success(f'后端：`{badge}`')
    st.markdown(out['text'])

# ==================== 调用链路（演示核心） ====================
st.divider()
st.markdown('#### 调用链路')
st.markdown(
    '`图像` → `YOLOv8+CNN 识别` → `结构化 JSON` → `Prompt 模板` → '
    f'`{out["backend"]}` → `解读文本`'
)

with st.expander('查看发给模型的完整 Prompt（工程细节）'):
    for i, msg in enumerate(out['messages']):
        st.markdown(f'**messages[{i}] · {msg["role"]}**')
        st.code(msg['content'], language='text')

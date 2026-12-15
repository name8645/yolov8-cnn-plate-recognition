# -*- coding: utf-8 -*-
"""大模型解读层：把 platesys 的结构化识别结果交给 LLM 做业务解读。

这是"车牌识别 + 大模型解读" demo 的核心模块，设计上刻意做成可演示、
可讲清楚工程细节的结构，而不是几行调 API 的脚本：

1. **统一接口**：BaseLLM 定义 chat()，下面挂三个后端实现
   - CloudLLM   : OpenAI 兼容 HTTP API（DeepSeek / 通义 / Kimi / OpenAI 都能用）
   - OllamaLLM  : 本机 Ollama（离线、免费）
   - RuleLLM    : 纯规则兜底，不联网也能解读，保证 demo 永远能跑
2. **自动降级**：backend='auto' 时按 云 -> Ollama -> 规则 探测，
   任意一个可用就用它，全不可用就落到规则模式，绝不抛异常给界面。
3. **零重依赖**：HTTP 只用标准库 urllib，不强制装 openai / langchain。
   配了 key 且想用官方 SDK的用户可选装，但不装也能跑。
4. **结构化输入**：Result -> 精简字典 -> prompt，不把图像/调试字段塞给模型。

前端页面只跟 interpret() / chat_once() 打交道，不直接接触后端细节。
"""
import json
import os
import re
import urllib.error
import urllib.request

# ==================== 省份简称映射（规则兜底 + prompt 常识） ====================
PROVINCE = {
    '京': '北京', '津': '天津', '冀': '河北', '晋': '山西', '蒙': '内蒙古',
    '辽': '辽宁', '吉': '吉林', '黑': '黑龙江', '沪': '上海', '苏': '江苏',
    '浙': '浙江', '皖': '安徽', '闽': '福建', '赣': '江西', '鲁': '山东',
    '豫': '河南', '鄂': '湖北', '湘': '湖南', '粤': '广东', '桂': '广西',
    '琼': '海南', '渝': '重庆', '川': '四川', '贵': '贵州', '云': '云南',
    '藏': '西藏', '陕': '陕西', '甘': '甘肃', '青': '青海', '宁': '宁夏',
    '新': '新疆',
}

# 常见地市首字母（仅规则兜底用，覆盖有限，够演示）
CITY_HINT = {
    'A': '省会/首府', 'B': '省内第二大城市', 'C': '省内第三大城市',
    '苏E': '苏州', '粤B': '深圳', '粤A': '广州', '沪A': '上海市区',
    '京A': '北京', '豫A': '郑州', '浙A': '杭州', '川A': '成都',
}

COLOR_TYPE = {
    'blue': '蓝底小型车',
    'green': '绿底新能源',
    'yellow': '黄底大型车',
}


# ==================== 后端实现 ====================
class BaseLLM:
    """所有后端共用的接口。chat 返回纯文本，失败抛异常由 interpret 兜底。"""
    name = 'base'

    def available(self):
        return False

    def chat(self, messages, task='interpret'):
        raise NotImplementedError


class RuleLLM(BaseLLM):
    """规则兜底：完全离线，根据结构化字段拼出有信息量的解读。

    保证没网、没 key、没 Ollama 时 demo 也能给出像样结果——
    这是面试现场最重要的保险。
    """
    name = 'rule'

    def available(self):
        return True  # 永远可用

    def chat(self, messages, task='interpret'):
        payload = _payload_from_messages(messages)
        return rule_interpret(payload, task)


class OllamaLLM(BaseLLM):
    """本机 Ollama：走 /api/chat，离线免费。探测失败即视为不可用。"""
    name = 'ollama'

    def __init__(self, model=None, host=None, timeout=3):
        self.model = model or os.getenv('OLLAMA_MODEL', 'qwen2.5:3b')
        self.host = (host or os.getenv('OLLAMA_HOST', 'http://127.0.0.1:11434')).rstrip('/')
        self.timeout = timeout

    def available(self):
        try:
            with urllib.request.urlopen(self.host + '/api/tags', timeout=1.5) as r:
                return r.status == 200
        except Exception:
            return False

    def chat(self, messages, task='interpret'):
        body = {
            'model': self.model,
            'messages': messages,
            'stream': False,
            'options': {'temperature': 0.3},
        }
        req = urllib.request.Request(
            self.host + '/api/chat',
            data=json.dumps(body).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
            method='POST',
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.loads(r.read().decode('utf-8'))
        return data.get('message', {}).get('content', '').strip()


class CloudLLM(BaseLLM):
    """OpenAI 兼容 HTTP API。DeepSeek / 通义 / Kimi / OpenAI 只需改 base_url+model。

    不装 openai SDK，直接发 HTTP，避免给 demo 增加依赖和版本坑。
    """
    name = 'cloud'

    def __init__(self, api_key=None, base_url=None, model=None, timeout=20):
        self.api_key = api_key or os.getenv('DEEPSEEK_API_KEY') or os.getenv('OPENAI_API_KEY') or ''
        self.base_url = (base_url or os.getenv(
            'LLM_BASE_URL', 'https://api.deepseek.com/v1')).rstrip('/')
        self.model = model or os.getenv('LLM_MODEL', 'deepseek-chat')
        self.timeout = timeout

    def available(self):
        return bool(self.api_key)

    def chat(self, messages, task='interpret'):
        body = {
            'model': self.model,
            'messages': messages,
            'temperature': 0.3,
            'stream': False,
        }
        req = urllib.request.Request(
            self.base_url + '/chat/completions',
            data=json.dumps(body).encode('utf-8'),
            headers={
                'Content-Type': 'application/json',
                'Authorization': 'Bearer ' + self.api_key,
            },
            method='POST',
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.loads(r.read().decode('utf-8'))
        return data['choices'][0]['message']['content'].strip()


# ==================== 结构化：Result -> prompt ====================
def result_payload(res):
    """把 platesys.pipeline.Result 压成精简字典，丢掉图像/调试字段。"""
    if res is None:
        return {'plate_no': '', 'color': None, 'error': '无识别结果'}
    return {
        'plate_no': res.plate_no or '',
        'color': res.color,
        'color_desc': res.plate_type or '',
        'color_conf': round(res.color_conf, 4),
        'chars': [{'char': c['char'], 'conf': c['conf']} for c in (res.chars or [])],
        'n_chars': res.n_chars,
        'expected_len': res.expected_len,
        'len_ok': res.len_ok,
        'quality': round(res.quality, 4),
        'detector': res.detector or '',
        'elapsed_ms': round(res.elapsed_ms, 1),
        'warnings': list(res.warnings or []),
        'error': res.error or '',
    }


SYSTEM = (
    '你是车牌识别结果解读助手。基于给定的结构化 JSON 用中文解读，事实不编造。'
    '输出不超过 3 行：第1行「号码 · 归属地 · 号牌类型」，'
    '第2行「可信度结论(关键数值)」，第3行仅在有异常告警时写「注意：…」，否则省略。'
    '不要复述 JSON，不要客套话。'
)

TASK_HINT = {
    'interpret': '请解读这块车牌：省份归属、号牌类型、识别可信度，以及需要注意的异常点。',
    'confidence': '请只分析这次识别的可信度：结合底色置信度、字符置信度、位数符合情况、质量分，指出最不可靠的环节。',
    'summary': '请把这批/这条识别结果整理成一句结论 + 三条要点，适合写进巡检报告。',
    'chat': '请回答用户关于这条识别结果的追问。',
}


def build_messages(payload, task='interpret', question=''):
    """构造 OpenAI / Ollama 通用的 messages 列表。"""
    user = TASK_HINT.get(task, TASK_HINT['interpret'])
    if task == 'chat' and question.strip():
        user += '\n\n用户追问：' + question.strip()
    user += '\n\n识别结果 JSON：\n' + json.dumps(payload, ensure_ascii=False, indent=2)
    return [
        {'role': 'system', 'content': SYSTEM},
        {'role': 'user', 'content': user},
    ]


def _payload_from_messages(messages):
    """从 messages 末尾的 JSON 还原 payload，供 RuleLLM 使用。"""
    if not messages:
        return {}
    text = messages[-1].get('content', '')
    m = re.search(r'识别结果 JSON：\s*(\{.*\})', text, re.S)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            return {}
    return {}


# ==================== 规则解读（兜底，也要讲得像样） ====================
def rule_interpret(p, task='interpret'):
    """无需 LLM，纯规则拼解读。三行内说清：是什么、准不准、要注意什么。"""
    plate = p.get('plate_no') or ''
    color = p.get('color')
    conf = p.get('color_conf', 0)
    quality = p.get('quality', 0)
    chars = p.get('chars') or []
    warnings = p.get('warnings') or []
    err = p.get('error')

    if err or not plate:
        reason = err or (warnings[0] if warnings else '未识别到车牌')
        return f'未识别到有效车牌：{reason}。\n建议：检查图片是否有完整车牌、光照是否充足。'

    # 行1：是什么 —— 号码 + 归属地 + 号牌类型，一句讲完
    prefix = plate[0] if plate else ''
    prov = PROVINCE.get(prefix, '未知省份')
    city = CITY_HINT.get(plate[:2]) or CITY_HINT.get(prefix, '')
    where = prov + (f'·{city}' if city else '')
    ctype = COLOR_TYPE.get(color, color or '未知')
    line1 = f'**{plate}** · {where} · {ctype}'

    # 行2：准不准 —— 结论前置，数字收进括号
    minc = min((c.get('conf', 1) for c in chars), default=1.0)
    lowc = sum(1 for c in chars if c.get('conf', 1) < 0.5)
    ok = p.get('len_ok')
    len_txt = ('位数符合' if ok else
               f'位数{len(chars)}/{p.get("expected_len")}不符' if p.get('expected_len') else '位数未校验')
    verdict = '较高' if quality >= 0.5 and not lowc else ('中等' if quality >= 0.3 or lowc <= 1 else '偏低')
    line2 = f'可信度**{verdict}**（质量 {quality:.3f} / 底色 {conf:.3f} / 最低字符 {minc:.3f}，{len_txt}）'

    # 行3：要注意 —— 有告警才说，没有就省掉
    line3 = ('注意：' + '；'.join(warnings)) if warnings else ''

    if task == 'confidence':
        return line2 + ('\n' + line3 if line3 else '')
    if task == 'summary':
        return f'{line1}\n{line2}' + ('\n' + line3 if line3 else '')
    if task == 'chat':
        return (f'{line1}\n{line2}' + ('\n' + line3 if line3 else '') +
                '\n\n（规则兜底模式；配置云端 Key 或启动 Ollama 可自由问答。）')
    return line1 + '\n' + line2 + ('\n' + line3 if line3 else '')


# ==================== 对外主接口 ====================
def resolve_backend(pref='auto'):
    """按偏好解析后端。auto 依次尝试 云 -> Ollama -> 规则。"""
    if pref == 'cloud':
        return CloudLLM()
    if pref == 'ollama':
        return OllamaLLM()
    if pref == 'rule':
        return RuleLLM()
    # auto
    for factory in (CloudLLM, OllamaLLM, RuleLLM):
        inst = factory()
        if inst.available():
            return inst
    return RuleLLM()


def interpret(res, task='interpret', backend='auto', question=''):
    """解读一条识别结果。

    返回 dict：backend / text / messages / payload。
    任何后端异常都会自动落到规则模式，保证界面永远拿得到结果。
    """
    payload = result_payload(res)
    messages = build_messages(payload, task, question)
    llm = resolve_backend(backend)
    try:
        text = llm.chat(messages, task)
        if not text.strip():
            raise ValueError('空响应')
        used = llm.name
    except Exception as e:
        text = rule_interpret(payload, task)
        used = f'rule（{llm.name} 调用失败，已降级：{type(e).__name__}）'
    return {'backend': used, 'text': text, 'messages': messages, 'payload': payload}


def backend_status():
    """给界面显示的后端可用性快照。"""
    cloud, ollama = CloudLLM(), OllamaLLM()
    return {
        'cloud': cloud.available(),
        'cloud_model': cloud.model,
        'ollama': ollama.available(),
        'ollama_model': ollama.model,
        'rule': True,
    }

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Streamlit 前端启动入口 —— 在 PyCharm 终端直接运行。

    python run_app.py                          # http://localhost:8501
    python run_app.py --server.port 8600       # 换端口
    python run_app.py --server.headless true   # 不自动弹浏览器
    python run_app.py --server.address 0.0.0.0 # 局域网内其他设备访问

等价写法：streamlit run app/main.py

为什么不直接让用户敲 `streamlit run`：
    1. 要先激活对的解释器，PyCharm 终端里 python 才是项目解释器；
    2. 必须站在项目根目录跑，否则 data/ weights/ 相对路径与 app 包的 import 都会出错；
    3. 缺依赖时这里能给出明确提示，而不是一句 ModuleNotFoundError。

所有命令行参数原样透传给 streamlit，端口等默认值写在 .streamlit/config.toml。
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
APP = os.path.join(ROOT, 'app', 'main.py')


def main():
    if not os.path.exists(APP):
        sys.stderr.write(f'[run_app] 找不到入口文件：{APP}\n')
        return 1

    try:
        from streamlit.web import cli as stcli
    except ImportError:
        sys.stderr.write(
            '[run_app] 未安装 streamlit。请先执行：\n'
            '    pip install -r requirements-streamlit.txt\n')
        return 1

    # 切到项目根：platesys 的路径全部基于 config.ROOT（跟随包位置，不依赖 cwd），
    # 但页面里的相对路径输入（如 data/demo/Car.jpg）依赖 cwd。
    os.chdir(ROOT)
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)

    print(f'[run_app] 项目根目录：{ROOT}')
    print(f'[run_app] 启动入口　：{APP}')
    print('[run_app] 访问地址　：http://localhost:8501  （端口以 .streamlit/config.toml 为准）')
    print('[run_app] 按 Ctrl+C 停止服务\n')

    sys.argv = ['streamlit', 'run', APP] + sys.argv[1:]
    return stcli.main()


if __name__ == '__main__':
    sys.exit(main())

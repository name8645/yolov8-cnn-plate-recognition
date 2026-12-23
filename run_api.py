#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""FastAPI 服务启动入口 —— 在 PyCharm 终端直接运行。

    python run_api.py                      # http://127.0.0.1:8000/docs
    python run_api.py --port 8080          # 换端口
    python run_api.py --host 0.0.0.0       # 允许局域网访问
    python run_api.py --reload             # 开发模式，改代码自动重启

等价写法：uvicorn api.app:app --host 127.0.0.1 --port 8000
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    try:
        import uvicorn
    except ImportError:
        sys.stderr.write('[run_api] 未安装 uvicorn，请先执行：\n'
                         '    pip install -r requirements-api.txt\n')
        return 1

    ap = argparse.ArgumentParser(description='车牌识别 FastAPI 服务')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--reload', action='store_true')
    args = ap.parse_args()

    os.chdir(ROOT)
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)

    print(f'[run_api] 项目根目录：{ROOT}')
    print(f'[run_api] 接口文档　：http://{args.host}:{args.port}/docs')
    print(f'[run_api] 健康检查　：http://{args.host}:{args.port}/health')
    print('[run_api] 按 Ctrl+C 停止服务\n')

    uvicorn.run('api.app:app', host=args.host, port=args.port, reload=args.reload)
    return 0


if __name__ == '__main__':
    sys.exit(main())

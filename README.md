# 车牌识别-基于YOLOv8与CNN的三色车牌端到端识别系统

一张图进去，定位框、底色、车牌号一起出来。检测用 **YOLOv8n**，底色和字符用 **CNN**，中间用底色语义（字符极性 + 位数先验）把各环节串成一条链。

蓝牌、绿牌、黄牌原本是三套独立代码，现已整合为**一套目录、一份配置、一个命令行入口**（`platesys` 2.0.0）。旧实现保留在 `legacy/` 仅作对照，不再作为运行入口。

本仓库在完整算法实现之上加了一层 **Streamlit Web 前端**，核心算法一行未改，全部复用 `platesys`。

| | 改前（legacy 三套代码） | 现在 |
|---|---|---|
| 真实场景图能定位到车牌 | 7 / 32 | **30 / 30** |
| 输出完整车牌号 | **0 / 32** | 有真值的 **5 / 5 全对** |
| 字符位数符合率（200 张抽样） | 0.670 | **0.990** |
| 检测 IoU（6 张精确标注） | 0.489 | **0.835**，6/6 命中 |
| 代码入口 | 3 套脚本各算各的路径 | `cli.py` 一套 + Web 前端 |

![前端首页](docs/screenshots/01_home.png)

---

## 目录

- [快速开始](#快速开始)
- [Web 前端](#web-前端)
- [FastAPI 接口](#fastapi-接口)
- [ONNX 导出](#onnx-导出)
- [目录结构](#目录结构)
- [算法流程](#算法流程)
- [模型与训练](#模型与训练)
- [数据说明](#数据说明)
- [评估方法](#评估方法)
- [已知局限](#已知局限)
- [文档与备份](#文档与备份)

---

## 快速开始

### 环境

Python 3.10+，依赖见 `requirements.txt`；要用 Web 前端则装 `requirements-streamlit.txt`。

```bash
pip install -r requirements.txt              # 只要命令行 / 训练 / 评估
pip install -r requirements-streamlit.txt    # 额外装 Web 前端（streamlit + pandas）
```

`torch` `torchvision` `opencv-python` `numpy` `pillow` 是核心；`ultralytics` 只用于 YOLO 检测，**不装也能跑**——检测会自动退化为纯 HSV 颜色掩码提案，只是精度下降。有 NVIDIA 显卡时自动用 CUDA，无需配置。

`requirements-streamlit.txt` 已通过 `-r requirements.txt` 引入原有全部依赖，只追加 `streamlit>=1.45` 和 `pandas>=1.5`。环境里已有基础依赖时，`pip install streamlit pandas` 即可。

### 启动 Web 前端（推荐）

PyCharm 终端切到**本项目根目录**，执行：

```bash
python run_app.py
```

浏览器自动打开 `http://localhost:8501`。首次进入识别页会加载三个权重，约 1 秒。

| 命令 | 作用 |
|---|---|
| `python run_app.py` | 默认端口 8501，自动弹浏览器 |
| `python run_app.py --server.port 8600` | 换端口 |
| `python run_app.py --server.headless true` | 不弹浏览器（服务器 / 远程环境） |
| `python run_app.py --server.address 0.0.0.0` | 允许局域网其他设备访问 |

等价写法 `streamlit run app/main.py`，但必须在项目根目录执行。`run_app.py` 会自动 `chdir` 到根目录并透传全部参数，缺依赖时给出明确提示，所以优先用它。

### 三步验证装好了

```bash
python cli.py doctor     # 环境 / 数据 / 权重自检 + 冒烟测试
```

`doctor` 会打印 torch 与 CUDA 状态、四个数据目录是否存在、三个权重的体积，最后拿 `data/demo/Car.jpg` 跑一遍端到端，预测应为 `苏E05EV8`。

### 命令行识别

```bash
python cli.py recognize --image data/demo/Car.jpg          # 单图
python cli.py recognize --image data/scenes                # 整个目录
python cli.py recognize --image "data/scenes/*.jpg" -q     # 通配符 + 每行一条
python cli.py recognize --image data/scenes --debug        # 同时存定位框/牌面/字符条
python cli.py recognize --image data/demo/Car.jpg --csv out.csv --json
```

单图输出示例：

```
Car.jpg
   底色      blue  (蓝牌·普通小型汽车)  置信度 0.868   候选来源 hsv   质量分 0.877
   车牌号    苏E05EV8   7/7 位   83ms
   逐字      苏(0.99)  E(0.96)  0(0.93)  5(0.99)  E(0.74)  V(0.99)  8(1.00)
   概率      blue 0.868  green 0.075  yellow 0.057
   ! 该结果来自 HSV 候选：YOLO 候选的端到端质量分更低（常见于车牌特写）
```

> 耗时 83ms 是模型已加载后的稳态值；首次调用含加载约 0.7~1s。上面这条告警正是[已知局限](#已知局限)第 2 条在输出里的体现——结果对，但来源是 HSV 而非 YOLO。

### 训练

```bash
python cli.py train --stage all                      # 底色 → 字符 → 检测，依次跑
python cli.py train --stage char --epochs 25         # 单阶段，覆盖轮数
python cli.py train --stage detect --epochs 30 --rebuild   # 强制重建合成检测数据集
```

三条支线都跑通，权重统一落在 `weights/`。本机（RTX 4060 Laptop）耗时：底色约 2 分钟、字符约 8 分钟、检测约 25 分钟。

### 评估

```bash
python cli.py eval --all              # 底色 / 检测 / 端到端 / 位数 四项，写 runs/eval/
python cli.py eval --all --no-yolo    # 消融：只用 HSV 提案，对比 YOLO 的贡献
python cli.py eval --length --sample 300
```

### 一键脚本

不想敲 `cli.py` 的话，`run.bat`（Windows 双击）和 `run.sh`（Git Bash / macOS / Linux）会自动定位 Python、检查依赖，再调 `cli.py`：

```bash
./run.sh                          # 识别 demo 图
./run.sh data/scenes --debug      # 识别目录 + 存调试图
./run.sh --doctor                 # 环境自检
```

Windows 下把 `./run.sh` 换成 `run.bat` 即可，参数相同。脚本会优先找 `D:\Anaconda3\python.exe`，找不到再退回 `python`，也可以用 `PYTHON` 环境变量指定解释器。

### 关键参数

| 参数 | 作用 |
|---|---|
| `--image` / `-i` | 图片路径、目录或通配符 |
| `--debug` | 输出定位框、矫正后牌面、字符条到 `runs/debug` |
| `--json` / `--csv` | 结构化输出，便于下游消费 |
| `--no-yolo` | 关闭 YOLO，只用 HSV 提案（消融对比） |
| `--no-rectify` | 关闭四角点透视矫正 |
| `--no-prior` | 关闭"第 1 位必须是省份简称"的位置先验 |
| `--device` | `cpu` / `cuda`，缺省自动检测 |
| `--quiet` / `-q` | 每行一条，便于脚本解析 |

作为库调用：

```python
from platesys import PlatePipeline

pipe = PlatePipeline()          # 自动选 device、自动加载三个权重
r = pipe.run('data/demo/Car.jpg')
print(r.plate_no, r.color, r.color_conf, r.elapsed_ms)
```

---

## Web 前端

前端只是 `PlatePipeline` 的一层壳：调用 `run_bgr` / `run` 和 `Result` 的公开字段，不碰算法实现。

### 单图识别

![单图识别](docs/screenshots/02_single_result.png)

- 三种输入：上传文件、内置示例（demo / scenes / plates_ext 共 40 余张）、手填路径
- 输出：带定位框和车牌号的标注图、底色与置信度、字符数 / 期望位数、候选来源（YOLO / HSV）、质量分、耗时
- 中间产物：透视矫正后的牌面、切分出的字符条、逐字灰度格 + 逐字置信度（低于 0.5 标红）
- 底色概率条、全部告警原文；单条结果导出 JSON / CSV

上图是 `data/demo/Car.jpg` 的实际运行结果：`苏E05EV8`，7/7 位，逐字置信度 0.74~1.00。

### 批量识别

![批量识别](docs/screenshots/03_batch_result.png)

- 三种输入：上传多张、内置目录（scenes / plates_ext / plates_color / demo）、自定义目录
- 进度条、汇总指标（总数 / 定位成功 / 位数符合 / 平均耗时 / 总耗时）
- 完整结果表，导出 CSV（带 BOM，Excel 不乱码）和 JSON
- 下拉任选一张查看详情与标注图

上图是 `data/scenes` 全部 31 张的实跑结果：定位成功 31/31，位数符合 28/31，平均 73 ms/张。

### 系统状态

![系统状态](docs/screenshots/04_system_status.png)

- 依赖版本、解释器路径、CUDA 状态
- 数据目录与权重文件的存在性与体积
- 一键冒烟测试：`data/demo/Car.jpg`，真值 `苏E05EV8`
- 当前生效配置（`platesys/config.py`）

### 侧边栏参数

三个页面共用一套开关：推理设备、启用 YOLO、四角点透视矫正、首位省份位置先验。任一项变化会自动重建管线。

### 前端实现要点

- **路径修正只做一次**。Streamlit 执行 `app/main.py` 时 `sys.path[0]` 是 `app/`，所以 `service.py` 和每个页面开头都把项目根插进 `sys.path`。
- **管线按参数缓存**（`st.cache_resource`），避免每次 rerun 重新加载三个权重。
- **上传文件走 bytes 解码**，绕开 OpenCV 在 Windows 上不认中文路径的问题（与 `platesys/io_utils.py` 的做法一致）。
- **中文车牌号用 PIL 绘制**。`cv2.putText` 画不出省份简称，会输出 `???`；标注文字改用 PIL + 系统中文字体，找不到字体才降级 ASCII。
- **告警原样透传**。已知局限在界面上都有对应提示，不粉饰。

### 前端常见问题

**启动报 `ModuleNotFoundError: No module named 'streamlit'`**
装依赖 `pip install -r requirements-streamlit.txt`；或在 PyCharm 里把项目解释器切到已装 streamlit 的环境。

**`streamlit run app/main.py` 报找不到 `app` 包 / `platesys`**
必须站在项目根目录执行，或直接用 `python run_app.py`。

**YOLO 状态显示 `off(hsv only)`**
`weights/plate_det.pt` 缺失或 ultralytics 未安装。此时自动退化为 HSV 提案，定位精度下降但仍可运行。

---

## FastAPI 接口

把 `platesys` 暴露为 HTTP 服务，**不修改 `platesys` 任何源码**。

启动（PyCharm 终端，项目根目录）：

```bash
pip install -r requirements-api.txt
python run_api.py                      # http://127.0.0.1:8000/docs
python run_api.py --port 8080          # 换端口
python run_api.py --host 0.0.0.0       # 允许局域网访问
python run_api.py --reload             # 开发模式
```

等价写法：`uvicorn api.app:app --host 127.0.0.1 --port 8000`。服务启动时加载一次模型并复用，接口返回 `plate_no`、`color`、`color_conf`、`color_probs`、`chars`（逐字置信度）、`box`、`quality`、`elapsed_ms`、`warnings` 等字段。

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/health` | 设备、YOLO / 底色 CNN / 字符 CNN 就绪状态 |
| `GET` | `/info` | 当前生效配置 |
| `POST` | `/recognize` | 上传单张图片，multipart 字段名 `file` |
| `POST` | `/recognize/batch` | 上传多张图片，multipart 字段名 `files` |
| `POST` | `/recognize/base64` | JSON `{"image_b64": "...", "filename": "car.jpg"}` |
| `POST` | `/recognize/path` | JSON `{"path": "data/demo/Car.jpg"}`，仅限项目 `data/` 目录内 |

调用示例：

```bash
curl -X POST http://127.0.0.1:8000/recognize \
  -F "file=@data/demo/Car.jpg"
```

实测结果（`data/demo/Car.jpg`）：`plate_no = "苏E05EV8"`、`color = "blue"`、`color_conf = 0.8678`、`chars` 7 项；`/recognize/path` 传入 `../` 越权路径返回 HTTP 403。交互式 OpenAPI 文档见 `/docs`。

---

## ONNX 导出

导出三个深度学习子模型到 `exports/onnx/`：

```bash
pip install -r requirements-api.txt
python export_onnx.py
```

| 文件 | 输入 | 输出 | 说明 |
|---|---|---|---|
| `plate_color_net.onnx` | `color_input` `(B,3,80,240)` | `color_logits` `(B,3)` | 底色 CNN，动态 batch |
| `modern_char_net.onnx` | `char_input` `(B,1,20,20)` | `char_logits` `(B,65)` | 字符 CNN，动态 batch |
| `yolov8n_plate.onnx` | `images` `(1,3,640,640)` | `output0` `(1,5,8400)` | YOLOv8n 检测器，opset 17 |

导出脚本会用 `onnx.checker` 校验图结构，并用 `onnxruntime` 实际跑一遍，与 PyTorch 输出对比最大绝对误差，结果写入 `exports/onnx/export_report.json`。实测两个 CNN 的误差为 `4.13e-05` / `1.43e-03`（GPU PyTorch vs CPU ONNX Runtime 数值差），YOLO ONNX 推理正常。

**边界说明**：整条流水线里的 HSV 提案、透视矫正、投影字符切分与候选重排序是 OpenCV/Numpy 后处理，无法合成单个 ONNX 图；导出的是三个可替换的深度学习子模型。ultralytics 导出时会先写纯 ASCII 临时目录再复制回 `exports/onnx/`，避开中文路径下 `cv2.imread` 静默失败的问题；脚本同时清理 ultralytics 顺带落在 `weights/` 的临时 `.onnx`。

---

## 目录结构

以下为仓库实际跟踪的文件结构（与 GitHub 仓库一致）：

```
车牌识别CarPlateRecognizition-streamlit/
├── .gitignore
├── .streamlit/config.toml      ★ 前端端口与主题
├── LICENSE
├── README.md
├── run_app.py                  ★ Web 前端启动入口（PyCharm 终端直接跑）
├── run_api.py                  ★ FastAPI 服务启动入口（PyCharm 终端直接跑）
├── export_onnx.py              ★ ONNX 导出与一致性校验
├── run.bat / run.sh            一键脚本（内部调用 cli.py）
├── cli.py                      唯一命令行入口（薄包装，实现在 platesys/cli.py）
├── requirements.txt            核心依赖
├── requirements-streamlit.txt  ★ 前端依赖（引用 requirements.txt）
├── requirements-api.txt        ★ FastAPI + ONNX 依赖
├── api/                        ★ FastAPI 服务包（不改动 platesys）
│   ├── __init__.py
│   ├── app.py                  路由与生命周期
│   ├── deps.py                 路径修正与管线依赖
│   └── schemas.py              请求/响应模型
├── app/                        ★ Web 前端应用包
│   ├── __init__.py
│   ├── llm.py                  大模型解读模块
│   ├── service.py              推理封装：管线缓存 / 上传解码 / 结果摊平 / 导出
│   ├── viz.py                  可视化：中文车牌号标注框、牌面、字符条、底色概率
│   ├── sidebar.py              多页共享的侧边栏（推理参数 + 管线状态）
│   ├── main.py                 首页：概览、环境快照、启动方式、已知局限
│   └── pages/
│       ├── 1_单图识别.py        上传 / 内置示例 / 本地路径，完整可视化
│       ├── 2_批量识别.py        多张或整目录，汇总表 + CSV/JSON 导出
│       ├── 3_系统状态.py        依赖、数据、权重自检 + 冒烟测试 + 配置
│       └── 4_大模型解读.py      识别结果的大模型解读
├── exports/onnx/
│   └── export_report.json      ★ ONNX 导出与一致性校验报告（不入库模型见下表）
├── docs/
│   ├── 改造说明.md             整合与算法调整的完整记录（含失败尝试）
│   ├── 量化评测报告.md          ★ 量化评测结果与简历表述
│   ├── 大模型解读设计说明.md
│   ├── 变更说明_大模型解读_20261215.md
│   ├── eval_data/              ★ 评测原始 JSON
│   └── screenshots/            ★ 本文档使用的实际运行截图
├── platesys/                   唯一核心包，全部逻辑在这里
│   ├── __init__.py
│   ├── cli.py
│   ├── config.py               唯一配置源：路径、超参、底色语义、阈值
│   ├── models.py               PlateColorNet（底色 CNN）、ModernCharNet（字符 CNN）
│   ├── detect.py               车牌检测：YOLO 提案 ∪ HSV 颜色掩码兜底
│   ├── color.py                底色分类推理（蓝 / 绿 / 黄）
│   ├── segment.py              透视矫正 + 投影切分字符
│   ├── recognize.py            字符识别 + 省份位置先验
│   ├── pipeline.py             端到端流程 + 候选重排序
│   ├── io_utils.py             中文路径安全的读写
│   ├── train_detect.py         YOLO 检测训练（合成数据集）
│   ├── train_color.py          底色 CNN 训练
│   ├── train_char.py           字符 CNN 训练
│   └── evaluate.py             统一评估（底色 / 检测 / 端到端 / 位数）
├── data/
│   ├── character/              16222 张 20×20 单字符图，65 类（10 数字 + 24 字母 + 31 省份）
│   ├── plates_color/           300 张整牌裁剪图（蓝 135 / 绿 105 / 黄 60），240×80
│   ├── scenes/                 31 张真实整车场景图（CCPD 的 blur / challenge 子集）
│   ├── plates_ext/             13 张外部来源整牌图（蓝 / 绿 / 黄分目录）
│   ├── demo/                   Car.jpg，真值 苏E05EV8
│   └── manifests/              数据来源清单，其中 plates_manifest.json 含 6 张真实图的精确框
├── legacy/                     整合前的旧实现，仅作对照
└── pic/                        原始工程自带的示例图片
```

**本地运行产物（`.gitignore` 排除，不在仓库中）**：

| 路径 | 说明 | 重建方式 |
|---|---|---|
| `weights/` | `plate_det.pt`、`color_net.pth`、`char_net.pth`、`yolov8n.pt` | `python cli.py train --all` |
| `exports/onnx/*.onnx` | `plate_color_net.onnx`、`modern_char_net.onnx`、`yolov8n_plate.onnx` | `python export_onnx.py` |
| `runs/` | 训练日志、评估报告、调试图 | `cli.py train` / `cli.py eval` |
| `backups/` | 本机完整备份 zip | 按需还原 |

**路径只有一处定义**：`platesys/config.py`。其余模块一律 `from .config import XXX`，换机器或换数据盘用环境变量覆盖即可：

| 环境变量 | 覆盖 |
|---|---|
| `PLATESYS_DATA` | 数据根目录 |
| `PLATESYS_WEIGHTS` | 权重目录 |
| `PLATESYS_RUNS` | 训练与评估产物目录 |
| `PLATESYS_DET_DATA` | 检测合成数据集目录（**必须是纯 ASCII 路径**，原因见下） |

---

## 算法流程

```
输入图
  │
  ├─ 检测（detect.py）：YOLOv8n 提案 ∪ HSV 三色掩码兜底，IoU 去重
  │        └─ 四角点 → 透视矫正（segment.warp_plate）
  │
  ├─ 底色（color.py）：PlateColorNet → 蓝 / 绿 / 黄 + 置信度
  │        └─ 决定字符极性（蓝牌白字 / 绿黄牌黑字）和位数先验（绿 8 位、蓝黄 7 位）
  │
  ├─ 切分（segment.py）：顶帽 / 黑帽二值化 → 列投影 → 按位数先验收敛 → 单字居中到 25×25
  │
  ├─ 识别（recognize.py）：ModernCharNet 65 类 → 首位省份位置先验
  │
  └─ 重排序（pipeline.py）：对前 3 个候选各跑一遍，取端到端质量分最高者
```

三个设计点值得说明。

**1. 检测用 YOLO，但保留 HSV 兜底。** 旧流程的定位是纯 HSV 色块统计且写死蓝色阈值，绿牌黄牌根本定位不到，整车图上还会被车身反光和车牌外的蓝色物体骗走。YOLO 学的是"车牌长什么样"，能扛反光、倾斜、多车场景；HSV 对已裁剪的整牌图几乎不漏。两者都只当**提案器**，谁对谁错交给后面的底色 CNN 和端到端质量分裁决。

**2. 底色是输入条件，不是附加标签。** 它同时决定字符极性和位数先验，位数先验又反过来参与分割收敛和候选排序——这是把三条支线真正粘成一条链、而不是三个模型各跑一遍拼结果的关键。

**3. 候选不止一个。** 检测器给 N 个候选，对前 3 个各跑一遍完整流程，用下式排序：

```
质量分 = sqrt(检测分) × (0.35 + 0.65×底色置信度) × 位数符合因子 × (0.3 + 0.7×字符平均置信度)
```

字符 CNN 很小，多跑两个候选的开销可以忽略。

---

## 模型与训练

### 检测：YOLOv8n，单类

| 项 | 值 |
|---|---|
| 骨干 | `weights/yolov8n.pt`（有则微调，无则 `yolov8n.yaml` 从头训） |
| 类别 | 1 类（`plate`） |
| 输入 | 640×640 |
| 超参 | 30 epochs / batch 16 / `amp=False` / `workers=0` / `seed=0` |
| 结果 | val mAP50 **0.995** / mAP50-95 **0.992** / P 1.000 / R 1.000 |

两个必须知道的坑：

- **合成数据集必须放纯 ASCII 路径**。ultralytics 内部用 `cv2.imread` 读图，中文路径会**静默返回 `None`**，训练直接崩在 0 张图。所以 `DETECT_DATA` 默认指向仓库的兄弟目录 `../platesys_detect_synth`，而不是仓库里面（仓库路径本身含中文）。
- **`amp=False`**。AMP 自检会去下载 `yolo26n.pt`，网络不通时会长时间卡住，纯 FP32 反而更稳。

**为什么检测数据集是合成的**：仓库里没有大规模带框的检测数据集——`plates_color` 只有底色标签，`scenes` 的 CCPD 图自带黄色标注框（不能拿来训练，否则模型学的是"找黄框"）。所以用 313 张真实整牌图 + 程序化车尾场景合成 1600 张训练图（含透视、旋转、亮度、模糊、JPEG 噪声，5% 负样本），再混入 **24 张真实标注图**（`manifests` 能关联出精确框的 6 张 × 4 次，占 1.5%）做域适配。

真实样本的比例是关键：试过 6%（重复 16 次），模型记住了那 6 张，训练内 IoU 0.96 但训练外的 `Car.jpg` 置信度掉到 0.06；压到 1.5% 后真实图 IoU 0.835、6/6 命中，泛化才是真的。

### 底色：PlateColorNet，3 分类

5 个 stride-2 卷积块（3→32→64→128→192→256）+ GAP + FC，0.76M 参数，不需要 GPU。

| 项 | 值 |
|---|---|
| 输入 | 3×80×240 RGB |
| 超参 | 40 epochs / batch 32 / Adam 3e-3 |
| 数据划分 | 按 dHash 同源组划分，同组多帧不跨集合（无验证集泄漏） |
| 结果 | test **44/44 = 1.000** |

| 划分 | 蓝 | 绿 | 黄 | 合计 |
|---|---:|---:|---:|---:|
| train | 94 | 75 | 41 | 210 |
| val | 21 | 15 | 10 | 46 |
| test | 20 | 15 | 9 | 44 |
| 合计 | 135 | 105 | 60 | 300 |

这个 100% 不代表模型强——底色在裁剪良好的图上几乎线性可分，换一套 HSV 阈值也能到 95%+。真正有信息量的是压力测试，**所有退化条件准确率都 ≥ 0.987**：

| 退化条件 | 准确率 |
|---|---:|
| 干净原图 / 轻微失焦 σ=1.2 / 明显失焦 σ=2.5 | 0.993 |
| 夜间欠曝 ×0.45 / 半分辨率再放大 / 旋转 7 度 | 0.993 |
| 过曝 ×1.7 / 四边裁掉 8% / JPEG q=18 | 0.987 ~ 0.997 |
| 欠曝 + 模糊 + 压缩 | 0.993 |

这里踩过一个值得记的坑：**亮度归一化的位置比它本身更重要**。第一版模型在夜间欠曝 ×0.45 下绿牌召回崩到 5.7%——它学的是"绿牌亮、蓝牌暗"，而 ×0.45 是纯全局缩放，色相不变、亮度全变。加 gamma 曝光增强只把召回拉回 29.5%；再加 `LumNorm`（逐图 `x / mean(x)`）时放错了位置，放在**标准化之后**——此时通道值有正有负，三通道均值可能接近 0 甚至为负，一除就把颜色关系翻转（蓝牌 B 通道变负、G/R 变正）。把顺序改成"先在 0~1 原始尺度做亮度归一化，再标准化"，欠曝场景从 88.3% 直接到 99.3%，与干净图持平。

### 字符：ModernCharNet，65 类

三层卷积（1→32→64→128）+ BN + ReLU + MaxPool + Dropout + FC，输入 20×20 灰度。

| 项 | 值 |
|---|---|
| 类别 | 65 = 10 数字 + 24 字母（无 I/O）+ 31 省份简称 |
| 超参 | 25 epochs / batch 256 / Adam 1e-3 |
| 数据 | 16222 张，训练 / 验证按 9:1 |
| 结果 | val **0.9772** |

`train_char.py` 修过一个静默缺陷：原来统计了 `best_acc` 却**保存最后一个 epoch** 的权重，长训练反而变差。现在只在验证集创新高时落盘。

### 模型选择

| 任务 | 方案 | 不选另一个的理由 |
|---|---|---|
| 定位 | YOLOv8n 单类 + HSV 兜底 | 纯 HSV 写死蓝色阈值，绿黄牌失效；纯 YOLO 在高光发白的图上会框住半个车身 |
| 底色 | 小 CNN（0.76M） | HSV 阈值法对亮度敏感，欠曝时绿牌召回崩到 5.7% |
| 字符 | 逐字 CNN + 投影切分 | 直接上 CRNN 需要万级带标注序列数据，本仓库没有 |

---

## 数据说明

| 数据 | 规模 | 标签 | 用途 |
|---|---|---|---|
| `data/character` | 16222 张 20×20 | 65 类目录 | 训练字符 CNN |
| `data/plates_color` | 300 张 240×80 | 3 类底色 | 训练底色 CNN |
| `data/scenes` | 31 张整车图 | 黄色框（不可训练） | 检测评估 / 演示 |
| `data/plates_ext` | 13 张整牌图 | 目录名 | 跨源泛化抽查 |
| `data/demo` | 1 张 | 苏E05EV8 | 冒烟测试 |
| `data/manifests` | 2 个 json | 6 张精确车牌框 | 检测评估的可靠 GT |

数据来源与清洗过程记录在 `data/manifests/manifest.json`。整合时发现 `src/external_test/plates` 与 `src/测试图/plates` 是同一批 13 张（MD5 完全一致），已去重。

**两行排版示意图的处理**：`data/scenes` 里 `sample_00_吉B2UCG挂` 和 `sample_01_晋BBAHUD` 是号码分两行印在牌面上的**排版示意图**（宽高比 2.0，真实车牌 3.1+），任何分割算法都读不对。它们被显式排除在端到端指标外，清单写在 `evaluate.py: NONSTANDARD`，可审计。曾试图用启发式判断（`_is_two_line`），但在 240×80 缩略图上会误判，所以改成显式清单。

---

## 评估方法

`python cli.py eval --all` 一次跑四项，结果写 `runs/eval/report_with_yolo.json`。

| 项 | 怎么算 | 注意 |
|---|---|---|
| 底色 | 44 张 test 集的准确率 + 混淆矩阵 | 干净裁剪图，接近上限 |
| 检测 | 6 张有精确框的图算 IoU / Recall@0.5；20 张用黄框近似 | 精确框那 6 张混在训练集里，**偏乐观** |
| 端到端 | 有完整真值的 5 张，字符串全等才算对 | 排除 4 个两行排版示意图 |
| 位数 | 200 张抽样，输出位数是否等于底色先验 | 反映分割是否切对，不看字对不对 |

评估刻意用了两套 GT：`manifests` 的精确框（可信但只有 6 张）和 CCPD 自带黄框（20 张但普遍比车牌本体大一圈，IoU 系统性偏低）。两者都报，只看单一数字容易误判。

---

## 已知局限

诚实列出，这些都是当前版本真实存在的问题：

1. **真实图检测指标样本量只有 6 张**，且这 6 张混在训练集里（重复 4 次），0.835 是训练内指标。可信的"训练外"证据只有 `data/demo/Car.jpg` 一张。
2. **`Car.jpg` 上 YOLO 检不准**，置信度 0.54、框住下半幅。该图蓝牌高光发白、横构图，训练集无此外观；端到端靠 HSV 候选胜出仍输出正确结果，但"优先用 YOLO"在这张图上没兑现。
3. **29 张 CCPD 模糊/挑战图的字符准确率无法定量评估**。图本身低分辨率、模糊、大角度倾斜，且无车牌号标注；实际输出有相当比例错字。这是数据质量叠加分割器对模糊图的脆弱性，不是调参能解决的。
4. **纯投影切分仍是瓶颈**。字符粘连、严重透视、大角度旋转时切不准。实质提升需要换检测模型（YOLO 检字 / DBNet）或直接上 CRNN 端到端识别。
5. **底色只覆盖蓝 / 绿 / 黄**，不含黄绿双拼、白牌、黑牌、使领馆牌。
6. **训练规模是教学/演示级**：检测 1600 合成 + 24 真实，底色 300，字符 16222。上生产至少需要万级真实标注。
7. **检测训练在第 22 轮遇到一次 CUDA 瞬时错误**（`unspecified launch failure`），取中断前第 20 轮的最优权重。属显卡/驱动偶发问题，重跑即可。

前端界面会把上述局限对应的告警原样显示（例如单图识别截图中 `苏E05EV8` 来自 HSV 候选的提示），不做粉饰。

---

## 文档与备份

- `docs/改造说明.md` — 整合过程、算法调整、**两次失败的尝试**（颜色掩码精修、真实场景图当背景）、六个真实缺陷的定位与修复、完整验证数据。想了解"为什么是这样"看这份。
- `docs/量化评测报告.md` — 整牌识别准确率（含蓝/绿/黄分项）、单图端到端耗时、两处改动前后对比、缺失项说明与简历成果表述；原始数据在 `docs/eval_data/`。
- `docs/screenshots/` — 本文档中的五张实际运行截图（首页 / 单图识别 / 批量识别 / 系统状态 / 大模型解读效果），由 Playwright 驱动本机 Chrome 实跑页面截取。
- `backups/` — 本机四个完整备份（不入库），按需还原：

| 备份 | 内容 | 大小 |
|---|---|---|
| `v0_original_20261211_0957.zip` | 改造前的原始仓库 | 34.6 MB |
| `v1_integrated_20261211_1017.zip` | 目录整合完成、算法未动 | 49.1 MB |
| `v2_final_20261211_1638.zip` | 最终版，含三个新权重（排除 `runs/` 中间权重） | 46.1 MB |
| `v3_大模型解读_20261215.zip` | 加入大模型解读页后的完整备份 | 58.6 MB |

- `legacy/` — 三套旧实现，数据路径已改指 `data/`，仍可运行做对照。

---

## 致谢

原始工程来自 [CarPlateRecognizition](https://github.com/wzh99/CarPlateRecognizition)（蓝牌 HSV + LeNet 方案），本项目在其数据与思路上重构为 YOLO + CNN 的完整链路。检测训练数据中的整车场景图来自 [CCPD](https://github.com/detectRecog/CCPD)。

License 见 [LICENSE](LICENSE)。

# EdgeFit Coach · 边缘协同的 AI 健身教练

树莓派 Pi 5 作为**端侧设备 A** 接 USB 摄像头，在端侧完成采样、压缩、运动门控和人形初筛等初步计算后发送；PC 作为**边缘侧设备 B** 运行 YOLO11n-pose 姿态估计与计数纠错，在网页仪表盘上实时输出**哑铃弯举次数、动作纠错和训练计划**。

> 树莓派在端侧“想清楚再发”，PC 在边缘“看懂动作”。

| | |
|---|---|
| **任务** | 哑铃二头弯举：实时计数、动作纠错、组数 × 次数训练计划 |
| **架构** | 端侧设备 A（树莓派 Pi 5）做初步计算 → 边缘侧设备 B（PC）跑神经网络分析 |
| **带宽** | 无人 / 静止场景最高 **−98.4%**（138 → 2.3 KB/s）；privacy 模式无人时 **0 字节** |
| **延迟** | 摄像头采集 → PC 收到 **p50 25 ms**（不含摄像头内部缓冲） |
| **端侧推理** | 树莓派上运行人形检测神经网络，**≈19 ms/帧** |
| **规模** | ≈3.5k 行运行时代码、76 个测试、四轮交叉代码审查 |

## 🎬 演示

<!-- ▼▼ 素材齐了以后在这里补三样东西：① 下面这一行换成演示视频链接；② 2–3 张关键画面（训练中 / 警告弹出 / 完成评分）；
     ③ 1–2 张硬件实拍（树莓派 + 摄像头，以及运行中的仪表盘）——任务书强调“真实设备、实拍”，照片是最直接的证据 ▼▼ -->

> **实拍演示视频：剪辑中，完成后在此替换。**

<!-- ▲▲ 视频占位结束 ▲▲ -->

视频按以下环节拍摄：

- **问题开场**：raw 模式下画面里没有人，上行仍然约 1.2 MB/s —— 没人看的摄像头也在不停地传。
- **event 模式**：静止时只剩每秒一次的心跳帧（实测约 20–35 KB/s），一有动作立刻恢复全帧率。
- **cascade 模式**：决定“发不发”的是树莓派上的神经网络。画面里没人，链路安静；人一入镜，恢复全帧率。
- **privacy 模式**：无人时是黑帧；入镜后只上传人形区域，背景从未离开过树莓派。
- **训练**：3-2-1 倒计时、语音报数；ROM 表盘的指针进入绿区代表幅度达标，每一次动作都会在柱状图上留下一根柱子。
- **纠错**：故意做半程、快速下放、甩躯干，警告横幅与语音逐条指出。
- **收尾**：训练完成评分、历史记录，一键关停后链路归零。

## 系统架构

```mermaid
flowchart LR
    subgraph A["端侧设备 A · 树莓派 Pi 5（能力较弱）"]
        CAM["USB 摄像头<br/>全局快门 720p MJPG"]
        PRE["初步计算<br/>raw / event / cascade / privacy"]
        NN["端侧神经网络<br/>人形检测 SSD int8 · LiteRT"]
        RL["上行预算<br/>令牌桶（可选）"]
        CAM --> PRE
        PRE -.->|cascade / privacy| NN
        PRE --> RL
    end
    LINK["ZMQ 传输<br/>按帧 JPEG + JSON 信封"]
    subgraph B["边缘侧设备 B · PC（能力较强）"]
        RECV["收帧 · 解码"]
        POSE["姿态估计<br/>YOLO11n-pose · DirectML"]
        CNT["计数与纠错<br/>滤波 · 迟滞状态机 · 视角补偿"]
        DASH["Web 仪表盘<br/>FastAPI + WebSocket"]
        DB[("SQLite<br/>训练历史")]
        RECV --> POSE --> CNT --> DASH
        CNT --> DB
    end
    RL --> LINK --> RECV
    DASH -.->|"控制信道：模式热切换 / 时钟偏移探测"| PRE
```

两台设备各司其职：**树莓派决定“这一帧值不值得发、发多少”**，PC 负责“看懂动作”。每一帧在端侧都是独立决策，所以四种模式可以在运行中随时切换，不需要重启推流。

### 与任务要求的对应

| 任务要求 | 本系统 |
|---|---|
| 由两台设备组成 | 树莓派 Pi 5（端侧 A）与 PC（边缘侧 B），两台真实设备 |
| 原始视频流来自端侧设备 A | USB 摄像头接在树莓派上 |
| 在端侧设备 A 上进行初步的计算处理 | 采样缩放与压缩、运动门控、端侧神经网络人形初筛、人形区域裁剪（四种模式） |
| 发送至边缘侧设备 B | ZMQ，按帧 JPEG + JSON 信封，经 Wi-Fi 与 Tailscale |
| 边缘侧设备 B 上运行基于神经网络的 AI 算法 | YOLO11n-pose 关键点检测（DirectML），加上计数与纠错逻辑 |
| 产生有价值的最终分析结果 | 实时计数、幅度 / 节奏 / 借力纠错、训练计划与历史记录 |

## 四种流模式

| 模式 | 树莓派上做什么 | 什么时候省带宽 | 实测 *（空场景 60% + 间歇运动）* |
|---|---|---|---|
| `raw` | 采样、缩放、JPEG 编码后全量发送（对照组） | — | 138.1 KB/s |
| `event` | 帧差运动门控：静止不发送；JPEG 质量随运动强度自适应 | 画面静止时 | **2.3 KB/s（−98.4%）** |
| `cascade` | 端侧神经网络做人形初筛，有人才发送 | 画面里没人时 | **≈ 0** |
| `privacy` | 只发送人形区域（外扩 30%、平滑跟踪），其余像素不出设备 | 没人时静默；有人时保护隐私 | **0 KB/s** |

四种模式可在网页上热切换（按钮或数字键 `1`–`4`），切换瞬间生效、推流不中断。

## 计数与纠错

选择弯举计数而不是单纯的逐帧检测，是因为计数和纠错依赖动作的时间结构：端侧“少发一帧”会不会影响最终结果，因此可以被量化（见「实测数据」）。

每一帧在 PC 上的处理链：**YOLO11n-pose 关键点 → One-Euro 滤波 → 视角补偿 → 双臂各自的迟滞状态机 → 动作事件**。

| 能力 | 做法 |
|---|---|
| **计数** | 左右臂各一台迟滞状态机（伸展 ≥140° / 屈臂 ≤110°），任一臂完成一次即计一次；相位切换需持续 60 ms 确认 |
| **全程 / 半程** | 单次动作的最低肘角 ≤75° 判全程，否则提示“幅度不足”；容差随关键点噪声自适应 |
| **节奏** | 分别记录举起（向心）与下放（离心）时长；下放 <1 s 提示“下放过快”，举起 >3.5 s 提示考虑减重 |
| **借力** | 单次动作期间肩膀水平位移超过躯干长度的 35%，判“躯干摆动” |
| **防误计** | 手腕实际行程不足一个上臂长度的“动作”被判为关键点跳变（例如哑铃遮挡手腕），拦截并单独计数 |
| **视角提示** | 由肩宽估计身体朝向并校正投影角；身体过于正对镜头时角度不可观测，直接提示调整机位 |

在此之上有**训练计划**（组数 × 次数、倒计时、组间休息、完成评分）、**语音教练**（浏览器语音合成：报数、警告、休息倒数）和 **SQLite 训练历史**。

## 实测数据

全部来自真实双机链路（树莓派 → PC，Tailscale 直连），方法与原始数据见 [docs/benchmarks.md](docs/benchmarks.md)。

| 指标 | 结果 |
|---|---|
| 四模式带宽（空场景 60% + 间歇运动） | raw 138.1 · event **2.3** · cascade **≈0** · privacy **0** KB/s |
| 四模式带宽（持续有人运动） | raw 1558 · event 1480 · cascade 1555 · privacy 2372 KB/s |
| 采集 → PC 收到 p50 | raw 25 ms · event 33 ms · cascade 47 ms · privacy 60 ms |
| 树莓派端侧神经网络（LiteRT SSD int8） | ≈19 ms/帧 |
| PC 推理（YOLO11n-pose @640） | DirectML 5.6 ms vs CPU 25.8 ms（约 4.5×） |
| 离线管线（测试视频 `curl_a`） | 端到端 32 fps，推理均值 13.1 ms；计出 5 次弯举（4 全程 + 1 半程） |

几个值得说明的发现：

- **智能模式省的是什么**：event 省“画面静止”的带宽，cascade / privacy 省“画面无人”的带宽。画面里始终有人且一直在动时，它们并不比 raw 省——privacy 甚至更耗带宽，因为它换来的是隐私和人形区域的数字变焦。
- **计数器自身有 ±1 的误差带**：在两段测试素材上，全带宽下的计数与人工核验结果相差 1 次以内，来源是阈值边缘动作的二值裁决。
- **带宽低到 64 KB/s 以下时计数失效**（送达帧率降到 2 fps 以下，状态机拿不到足够的相位信息）。
- **换更强的模型没有换来更好的结果**：yolo26n-pose 的论文 mAP 更高，但在同样的素材上少计了 1–3 次，所以保留了 yolo11n-pose。

## 关键设计决策

- **按帧 JPEG，而不是 H.264 视频流。** Pi 5 没有硬件视频编码器，软编码会挤占端侧神经网络的 CPU；更重要的是，门控、级联、质量自适应、区域裁剪都是“逐帧独立”的决策，按帧编码天然契合。
- **端侧用一个真正的神经网络参与决策。** 题目要求端侧做“初步计算”，我们不止做了采样和压缩——cascade / privacy 模式下，树莓派上的检测网络直接决定一帧的去留。
- **所有时间常数用“秒”而不是“帧”。** 送达帧率会随模式和链路变化（实测从 30 fps 到 2.4 fps），按帧计数的去抖和宽限在不同帧率下语义会漂移；滤波器也喂入真实帧间隔。
- **角度不可观测时宁可提示，不硬算。** 身体正对镜头时肘角的投影严重失真，此时系统提示调整机位，而不是给一个看似精确的错数。
- **用实测否决纸面指标。** 模型选型、是否提升帧率，都以本系统上的 A/B 结果为准。

## 代码导览

```
edge/              端侧（树莓派）
  edge_main.py       主循环：采集线程 → 预处理 → ZMQ 推流；控制信道（模式热切换 / 限速 / 时钟探测）
  preprocess.py      四种预处理：raw / event / cascade / privacy
  cascade.py         LiteRT 人形检测器（int8 量化与结果解码）
  sources.py         摄像头与视频文件源（MJPG 协商及校验、断线重试）
server/            边缘侧（PC）
  pipeline.py        接收 → 推理 → 计数 → 标注 的共享流水线（控制台与网页共用）
  inference/         ONNX Runtime 后端工厂（DirectML / OpenVINO / CPU）与 YOLO-pose 前后处理
  analysis/          计数与纠错：curl_counter.py（状态机、节奏、防误计）· geometry.py（角度与视角补偿）· filters.py（One-Euro）
  session.py         训练计划状态机（倒计时 / 组 / 休息 / 完成）
  history.py         SQLite 训练历史
  power.py           电源管理：一键开关树莓派推流与本地推理
  app.py             FastAPI + WebSocket 仪表盘后端
  receiver.py        控制台前端
dashboard/         网页仪表盘（单页、无构建步骤）+ 本地 vendored Chart.js
common/            两端共享的线协议（帧信封、控制消息）与本机配置读取
scripts/           部署、基准测试、离线管线、任务精度实验
tests/             76 个单元 / 集成测试
docs/              实验数据与文档
models/            已导出的 ONNX / TFLite 模型
videos/            测试视频
```

其他文档：

- [docs/benchmarks.md](docs/benchmarks.md) —— 量化实验的完整方法、数据与解读
- [docs/demo_video_plan.md](docs/demo_video_plan.md) —— 演示视频分镜脚本
- [docs/prototype_dashboard.html](docs/prototype_dashboard.html) —— 仪表盘交互原型（模拟数据，可直接用浏览器打开）

## 如何验证

以下两条命令在本机环境（Windows + DirectML）上验证通过：

```bash
.venv\Scripts\pytest -q
# 76 passed

.venv\Scripts\python scripts\offline_pipeline.py videos\curl_a.mp4 --backend dml
# RESULT: 5 reps (4 full / 1 half)，并输出带骨架与计数的标注视频
```

真机实验脚本：`scripts/benchmark.py`（四模式 × 限速的带宽与延迟）、`scripts/task_accuracy.py`（计数误差 vs 送达带宽）。

## 开发过程

代码随项目推进逐步提交，提交信息记录了每一步做了什么、为什么。

| 日期（2026） | 阶段 | 内容 |
|---|---|---|
| 11-22 | 搭建 M0 – M4 | 仓库骨架与离线计数管线 → 跨机链路 → event 模式 → 摄像头接入 → 仪表盘 → cascade / privacy → 量化基准；电源管理与训练计划 |
| 11-22 – 11-23 | 交叉审查 | 四轮代码审查，发现的问题全部修复；测试从 13 个增加到 71 个 |
| 11-22 – 11-23 | 优化轮 | 节奏反馈与训练历史、时间常数改用秒、视角补偿、仪表盘重构、计数误差与带宽的关系实验 |
| 12-21 | 收尾 | README 重写；本机配置迁出仓库；测试增加到 76 个 |

## 硬件与运行

| 设备 | 配置 | 角色 |
|---|---|---|
| 树莓派 Pi 5 Model B（4GB） | Ubuntu 24.04 · Python 3.12 · USB 全局快门摄像头（720p MJPG） | 端侧设备 A |
| PC | Intel Core Ultra 5 125H · AMD Radeon RX 9070 GRE · Windows 11 · Python 3.12 | 边缘侧设备 B |
| 网络 | 树莓派经 Wi-Fi 接入局域网；两机通过 Tailscale 组网，局域网内为直连 | 传输 |

运行步骤：

```bash
# ⓪ PC：填写自己的设备信息（只需一次）。config.local.json 不提交
copy config.example.json config.local.json
# ① PC：把端侧代码、模型、测试视频同步到树莓派（需要 SSH 可达）
bash scripts/deploy_pi.sh
# ② 树莓派：安装端侧依赖（cascade / privacy 需要 LiteRT）
cd ~/edgefit && bash scripts/setup_pi.sh --with-litert
# ③ PC：启动仪表盘，在网页右上角点 ⏻ 开启整套系统（或双击 scripts\start_system.bat）
.venv\Scripts\python server\app.py      # http://127.0.0.1:8000
# ④ 用完后在网页点 ⏻ 关停（或双击 scripts\stop_system.bat）：推流与推理全停，摄像头释放
# 命令行也可以直接控制端侧设备：python -m server.power status | on | off
```

设备地址等本机信息不在仓库里，统一放在 `config.local.json`（模板见 [`config.example.json`](config.example.json)），同名的大写环境变量优先级更高：

| 配置键 | 说明 |
|---|---|
| `edge_connect` | PC 连接的端侧帧流地址，如 `tcp://<树莓派 IP>:5555` |
| `pi_user` / `pi_host` / `pi_key` / `pi_dir` | 电源管理与部署脚本使用的 SSH 用户、主机、密钥路径、端侧目录 |
| `EDGE_BACKEND` / `EDGE_MODEL` | 推理后端（`dml` / `cpu` / `openvino`）与模型（仅环境变量） |

> 树莓派直连 PyPI 较慢，`ai-edge-litert` 的 aarch64 wheel 是在 PC 上下载后传过去安装的。

## 已知局限

- **单人、侧向机位效果最好。** 系统按单人设计；建议身体侧向镜头 45°–90°，正对镜头时肘角不可观测。
- **人离镜头太远时精度下降。** 人占画面比例小时关键点噪声变大；人形区域裁剪（privacy 模式）可以起到数字变焦的作用，但尚未做成通用方案。
- **端侧检测器偏弱**（mAP 23.4）。近距离半身入镜时会间歇漏检，目前用更低的置信度阈值和 1.5 秒的持续窗补偿。
- **窄带下没有闭环。** 可以在端侧设置上行预算，但还没有根据送达质量自动调节码率。
- **延迟口径不含摄像头内部缓冲**（此类相机典型为 60–150 ms）。

## 致谢与素材

预训练模型取自公开权重，没有自行训练；传输协议、端侧预处理、计数与纠错、仪表盘等代码为本项目实现。

- 姿态模型 [YOLO11n-pose](https://docs.ultralytics.com/tasks/pose/)（Ultralytics，AGPL-3.0）；端侧人形检测模型 [SSD-MobileNet v1 int8](https://github.com/Arm-Examples/ML-zoo)（Arm-Examples，Apache-2.0）
- [LiteRT](https://ai.google.dev/edge/litert) · [ONNX Runtime / DirectML](https://onnxruntime.ai/) · [ZeroMQ](https://zeromq.org/) · [FastAPI](https://fastapi.tiangolo.com/) · [OpenCV](https://opencv.org/) · [Chart.js](https://www.chartjs.org/)（MIT）
- 测试视频素材来自 [Pexels](https://www.pexels.com/)（Pexels License）

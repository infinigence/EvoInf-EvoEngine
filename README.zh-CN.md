<div align="center">

<h1>
  <img src="./assets/EvoEngine.svg" width="360" alt="EvoInf · EvoEngine" />
</h1>

<p><b>一个模型，一套推理引擎 —— 面向推理引擎的上游优化孵化器（Optimization Foundry）。</b></p>

<p>
  <img src="./assets/evoengine-hero.webp" width="100%" alt="模型计算图穿过紫色的 EvoEngine 标志和验证层，汇入一块芯片。" />
</p>

<p>
<a href="https://arxiv.org/abs/2611.37129"><img src="https://img.shields.io/badge/arXiv-2611.37129-b31b1b.svg" alt="arXiv:2611.37129"></a>
<a href="README.md#citation"><img src="https://img.shields.io/badge/DAI-'26-4b8bbe.svg" alt="DAI '26"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License: Apache-2.0"></a>
<a href="#python-版本"><img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+"></a>
</p>

<p>
<a href="#最新动态">最新动态</a> ·
<a href="#支持的目标">支持的目标</a> ·
<a href="#快速开始">快速开始</a> ·
<a href="#运行模型">运行模型</a> ·
<a href="#跨引擎演示">演示</a> ·
<a href="#工作原理">工作原理</a> ·
<a href="#性能实测">性能实测</a> ·
<a href="#使用">使用</a> ·
<a href="docs/README.md">文档</a> ·
<a href="README.md">English</a>
</p>

</div>

**EvoEngine 是面向编程智能体的上游推理优化孵化器（Optimization Foundry）。**
它把单个模型、设备与负载隔离在极简而完整的引擎沙盒中，让智能体可以直接看清完整的前向计算、缓存操作与生成循环，而不必在庞杂的多后端服务化框架里摸索。
独立的只读验收面会对照固定参考实现检查正确性，并做配对端到端计时。
经过验证的优化路径既可以直接作为独立引擎部署，也可以以 [上游 PR 形式反哺](docs/PORT-AN-OPTIMIZATION.md)给 [ApxInf](https://github.com/infinigence/ApxInf)、vLLM、SGLang 等成熟开源推理引擎，或移植到自定义运行时——用极简沙盒承接 Agent 探索复杂度，用成熟引擎承接生产级多后端维护与服务化能力。

[支持的目标](#支持的目标)覆盖语言生成、多模态预测、音视频生成、机器人控制和世界模型仿真，涉及 Apple Silicon、NVIDIA GPU 和 Jetson 设备。

EvoEngine 在 [DAI ’26 论文](https://arxiv.org/abs/2611.37129)中使用原名 **EngineTailor**。
[Python 包和命令行工具](docs/NAMING.md)仍使用 `enginetailor`。
[论文实验索引](PAPER.md)列出了对应实现，[优化记录](recipes/INDEX.md)说明了各项技术的适用条件。

<a name="最新动态"></a>

## 最新动态 🔥

- [2026/12] [Muse Glimmer 1.5 30B](docs/cases/MUSE-GLIMMER-M5ULTRA.md) 在 M5 Ultra 上实测，oMLX 0.8.8 启用 DFlash-2 后，同一条短对话中服务端每个输出 token 的耗时中位数从 19.055 毫秒降至 **7.244 毫秒**，降低 **61.98%**。
- [2026/12] [Pi0.5](docs/cases/PI05-ORIN.md) 在 Jetson AGX Orin 上采用严格 BF16 精度，单次动作推理延迟从初始版本的 866.2 毫秒降至 **190.3 毫秒**，加速 **4.55 倍**。
- [2026/12] [Qwen3.5-2B](docs/cases/QWEN35-2B-RTX5070.md) 在 RTX 5070 Laptop GPU（8 GB）上处理 4K 输入后，BF16 解码速度从 eager 模式的 32.8 tok/s 提升至 **68.4 tok/s**，加速 **2.09 倍**。
- [2026/12] [Qwen4-35B-A3B-FP8](https://github.com/infinigence/ApxInf/pull/283) 在 M5 Ultra 上单路解码最高达 **214.4 tok/s**（ApxInf `q4_ultra`，1K 输入）。
- [2026/12] [Inkling-2-Mini](https://github.com/infinigence/ApxInf/pull/284) 在 M5 Ultra 上单路解码最高达 **355.9 tok/s**（ApxInf，稠密层 Q8 量化，OpenCode 提示）。
- [2026/12] [MiniMax-H3 Fast](#性能实测) 在 M5 Ultra 上生成 107 帧视频，速度达原版 `h3.c` 的 **1.92 倍**。

## 工作原理

<p align="center">
  <img src="docs/assets/evoengine-foundry.png" width="100%" alt="EvoEngine 优化孵化器架构：独立目标沙盒与隔离 worktree 中的 Manager/Worker 闭环协作，经只读验收面依次完成 guard、正确性、负对照与独立重跑后，按需交付为独立引擎、上游推理引擎 PR（ApxInf/vLLM/SGLang）或自定义运行时，并将验证结论沉淀至 recipes/。">
</p>

<details>
<summary>原始论文示意图（单模型隔离动机与控制面流程）</summary>

<img src="docs/assets/enginetailor-overview.png" width="100%" alt="单个模型的前向计算、缓存和生成循环可以放在一起分析。">

<img src="docs/assets/enginetailor-architecture.png" width="100%" alt="Manager Agent 向隔离 worktree 中的 Worker Agent 派发有界任务；修改排队进入受保护的验收面，依次经过 guard、正确性、重跑和接纳，结果为 ADMIT、REJECT 或 STOP；结论沉淀到共享底座。">

</details>

1. 固定负载、正确性检查、性能门槛和预算。
2. Manager 分析当前引擎的性能，把不同瓶颈分给独立的 Worker。
3. 验证程序检查正确性并独立复测。达到预设性能目标的改动可记为 `WIN`，通过独立配对测量确认有稳定收益的改动可记为 `ENABLE`。两者都必须通过全部验收检查。
4. 每次合入后，其余候选都要基于新版本重新验证。项目记录每次尝试的结果及适用条件。
5. 参考[跨引擎移植指南](docs/PORT-AN-OPTIMIZATION.md)与[优化记录](recipes/INDEX.md)，将验证通过的路径交付为独立目标引擎、提交为成熟推理引擎的上游 PR，或接入自定义运行时。

以 Inkling-2-Mini 为例，[词表筛选](recipes/certified-quantized-screen-for-exact-argmax.md)把每次验证中输出层的耗时从 1,092.5 微秒降到 510.5 微秒，六个请求合计却只省了 2.30 秒。首次测试的首 token 延迟还超出了限制。[跨引擎移植指南](docs/PORT-AN-OPTIMIZATION.md)解释了团队如何复测，以及移植后还要检查什么。

### 从沙盒到生产引擎（ApxInf 反哺实践）

在 EvoEngine 沙盒中发现并验证的优化路径，已多次以 PR 或原生实现形式反哺到 ApxInf 等成熟引擎：

| 模型 | 上游交付 | 实测亮点 |
|---|---|---|
| Qwen4-35B-A3B-FP8 | [ApxInf PR #283](https://github.com/infinigence/ApxInf/pull/283) | M5 Ultra 单路解码峰值 **214.4 tok/s**（`q4_ultra`，1K 输入） |
| Inkling-2-Mini | [ApxInf PR #284](https://github.com/infinigence/ApxInf/pull/284) | M5 Ultra 单路解码峰值 **355.9 tok/s**（稠密层 Q8，OpenCode；含带界量化 argmax 筛选） |
| MiniMax-H3 | [ApxInf PR #290](https://github.com/infinigence/ApxInf/pull/290) | Metal 移植版生成的 601 帧画面与 8 条解码音轨全部匹配参考输出 |
| Clef-Flash 9B | [`apxinf-metal`](https://github.com/qhy991/apxinf-metal) · [`apxinf-mario-demo`](https://github.com/qhy991/apxinf-mario-demo) | M1 Pro 单请求延迟 **2458 ms → 1446 ms**（**1.70×**，`gpu-ane-columns`） |

## 性能实测

| 模型与设备 | 负载 | 基线 | EvoEngine | 变化 |
|---|---|---:|---:|---:|
| [Qwen3-4B](PAPER.md) · SM100 | BF16，并发 16 | 上一版本：3,078.6 token/s | 4,654.8 token/s | **吞吐量提高 51.2%** |
| [Pi0.5](docs/cases/PI05-ORIN.md) · Jetson AGX Orin | 严格 BF16，单次动作请求 | 初始版本 866.2 毫秒 | 190.3 毫秒 | **加速 4.55 倍** |
| [Qwen3.5-2B](docs/cases/QWEN35-2B-RTX5070.md) · RTX 5070 Laptop | BF16，单请求，4K 输入，生成 128 个 token | eager 解码 32.8 tok/s | 68.4 tok/s | **加速 2.09 倍** |
| [Inkling-2-Mini](docs/cases/INKLING2-M5ULTRA.md) · M5 Ultra | 六个请求，输入 1K 至 100K token | oMLX 0.8.2，关闭 MTP：703.78 秒 | 305.30 秒 | **加速 2.31 倍** |
| [Qwen4-35B-A3B-FP8](docs/cases/QWEN4-M5ULTRA.md) · M5 Ultra | 输入 1K、4K、16K，解码不计首 token | oMLX 0.8.2：13.543 毫秒/token | 8.460 毫秒/token | **加速 1.60 倍** |
| [MiniMax-H3](docs/cases/MINIMAX-H3-M5ULTRA.md) · M5 Ultra | 六个 22 帧音视频镜头 | 修复确定性问题的 `h3.c`：336.41 秒 | 240.01 秒 | **加速 1.40 倍** |

Qwen3-4B 数据来自[论文](PAPER.md)。Pi0.5 和 Qwen3.5-2B 分别以自身早期实现为基线。
[Pi0.5 与 PhyAI 的同场测试](docs/cases/PI05-ORIN.md#latency)中，EvoEngine 用时 **313.27 毫秒**，PhyAI 用时 **333.88 毫秒**。
后续测得 190.3 毫秒时，没有同步复测 PhyAI。

后三项来自 Mac Studio（80 核 GPU、96 GB 统一内存）上的实验。Qwen4 仅保留历史对比，公开版不含该引擎。

**MiniMax-H3**：表中的无损模式另测了一个 107 帧镜头，耗时降低 2.92%。
后续实验在同一镜头上启用 Fast 模式，采用 BF16 视频解码并跨去噪步复用计算结果。
两组配对测试中，生成耗时中位数从原版 `h3.c` 的 561.41 秒降至 292.81 秒（**1.92 倍**）。
Fast 样片通过了人工评审，但并非逐字节一致。
另行测试的 [ApxInf Metal 移植版](https://github.com/infinigence/ApxInf/pull/290)生成的 601 帧画面和 8 条解码音轨均与参考输出一致。

## 支持的目标

<p align="center">
  <img src="docs/assets/evoengine-multibackend-delivery.png" width="100%" alt="解耦的多后端沙盒与任意交付模式：后端无关的控制面通过轻薄 CLI 契约驱动各硬件独立沙盒，每个沙盒的验证结果都可交付为独立引擎、上游推理引擎 PR（ApxInf、vLLM、SGLang）或自定义运行时。">
</p>

各硬件沙盒通过轻薄的 CLI 契约彼此解耦，互不引入依赖；任意硬件沙盒的验证结果均可按需交付为独立引擎、上游推理引擎 PR 或自定义运行时。其他加速器可沿同一契约扩展，目前 `main` 分支上已验证的目标如下：

| 模型 | 类型 | 设备 | 边缘 | 源码 | 启动配置 |
|---|---|---|:-:|---|---|
| Qwen3-4B | LLM | NVIDIA SM100 | | [`models/qwen3`](enginetailor/models/qwen3/) | [Broker 配置](targets/qwen3-4b-sm100-b1-bf16-pp4k8k-tg128/experiment.json) · [单卡本地配置](targets/qwen3-4b-sm100-b1-bf16-pp4k8k-tg128/experiment-local.json) |
| Llama-3.1-8B | LLM | NVIDIA SM100 | | [`models/llama`](enginetailor/models/llama/) | 仅源码 |
| Oasis-500M | 世界模型 | NVIDIA SM100 | | [`models/oasis`](enginetailor/models/oasis/) | 仅源码 |
| Qwen3.5-2B | LLM | RTX 5070 Laptop | ✓ | [`models/qwen35`](enginetailor/models/qwen35/) | [案例报告](docs/cases/QWEN35-2B-RTX5070.md) |
| Pi0.5 | VLA | Jetson AGX Orin | ✓ | [`models/pi05`](enginetailor/models/pi05/) | [案例报告](docs/cases/PI05-ORIN.md) |
| Wall-OSS-0.5 | VLA | Jetson AGX Thor | ✓ | [`models/walloss`](enginetailor/models/walloss/) | 仅源码 |
| Qwen3-0.6B | LLM | Apple M4 | ✓ | [`models/mlx`](enginetailor/models/mlx/) | [Apple silicon 配置](targets/qwen3-06b-m4-bf16/optimization-v2.json) |
| MiniCPM5-2B | LLM（投机解码） | Apple M4 | ✓ | [`models/minicpm`](enginetailor/models/minicpm/) | [M4 目标](targets/minicpm5-2b-m4-bf16-agent-v1/) |
| d3-lite | 决策模型 | Apple M1 Pro | ✓ | [`models/d3lite`](enginetailor/models/d3lite/) | 仅源码 |
| Qwen3.5-4B + DLite | LLM（投机解码） | Apple M4 | ✓ | [`models/qwen35_dlite`](enginetailor/models/qwen35_dlite/) | [M4 目标](targets/qwen35-4b-dlite-m4-bf16-v1/) |
| MiniMax-H3 | 音视频 DiT | Apple M5 Ultra | ✓ | [`models/minimax_h3`](enginetailor/models/minimax_h3/) | [M5 Ultra 目标](targets/minimax-h3-native-m5ultra-v1/) · [案例报告](docs/cases/MINIMAX-H3-M5ULTRA.md) |
| Inkling-2-Mini | LLM（100K） | Apple M5 Ultra | ✓ | [`models/inkling2`](enginetailor/models/inkling2/) | [M5 Ultra 目标](targets/inkling2-native-m5ultra-v1/) · [案例报告](docs/cases/INKLING2-M5ULTRA.md) |
| Clef-Flash 9B | 多模态，4-bit | Apple M1 Pro / M4 | ✓ | [`models/clef_flash`](enginetailor/models/clef_flash/) | [M1 Pro 目标](targets/clef-flash9b-4bit-m1pro-text-b1-4k/) · [M4 目标](targets/clef-flash9b-4bit-m4-text-b1-4k-v1/) |

**Muse Glimmer 1.5 30B** 的[验收工具](enginetailor/models/muse_glimmer/)收录在 `main` 和 `base-metal`。
[M5 Ultra 案例](docs/cases/MUSE-GLIMMER-M5ULTRA.md)分别介绍了 oMLX 的 DFlash-2 选配和原生 Metal 路径未通过速度验收的原因。
[ApxInf PR #318](https://github.com/infinigence/ApxInf/pull/318) 提交了文本生成和可选的投机解码支持。

Qwen3-0.6B 的[运行脚本](enginetailor/models/mlx/runner.py)用 `mlx-lm` 加载模型，再替换该实例中的算子。论文使用 M1 Pro，仓库里的示例配置使用 M4。

两个 Qwen3 示例的验证命令如下：

| 启动配置 | Gate | Benchmark |
|---|---|---|
| Qwen3-0.6B，Apple M4 | `python -m enginetailor.models.mlx.gate_questions --candidate-variant fusion` | 同一条命令，输出 `median_ms_per_token` |
| Qwen3-4B，SM100 | `python -m enginetailor.models.qwen3.gate` | `python -m enginetailor.models.qwen3.bench_pp_tg --depths 4096,8192` |

gate 加 `--negative-control` 可检查它能否拒绝被破坏的输出。
每个自带启动配置都锁定了最近一次运行时的设备型号和显存，启动前请改成你自己的设备。仅源码的目标
随仓库发布模型代码、gate 和 benchmark，启动配置需要按「优化你自己的目标」自己编写。
论文各部分与代码的对应关系见 [PAPER.md](PAPER.md)。

## 快速开始

| 你想做什么 | 从哪里开始 |
|---|---|
| 复现已验证的模型、查看优化代码 | `main` · [模型实现](enginetailor/models/README.md) |
| 从最小示例接入新模型 | `base` · [Llama 和 CPU 自检](docs/SUBSTRATE.md) |
| 在 Apple Silicon 上复用算子、工具和经验 | [Metal 基座](docs/TARGET-LIFECYCLE.md#metal) · [Metal 源码来源](docs/METAL-HISTORY.md) |

从 [infinigence](https://github.com/infinigence) 克隆仓库到 `EvoInf-EvoEngine` 目录。
先在 `main` 上运行 CPU 示例，无需 GPU 或模型权重。

### Python 版本

| 环节 | Python |
|---|---|
| 底座与 CPU 自检（`python -m enginetailor.smoke`、`python -m enginetailor.substrate`） | 3.11 或更新 |
| macOS CPU 示例（推荐） | 3.12 |
| Apple MLX 线（`environments/requirements-mac.lock`） | 3.14 |
| CUDA 目标线（`targets/common.env`） | 3.12 |
| CI 矩阵（`.github/workflows/ci.yml`） | 3.11 与 3.12 |

`requirements-dev.txt` 会从公开仓库 [`github.com/qhy991/metalinfer`](https://github.com/qhy991/metalinfer)
拉取一个固定版本的第三方包，所以 CPU 示例不需要 GPU 或权重，但需要能访问该仓库的网络。

macOS 自带的 `/usr/bin/python3` 是 3.9，装不了 `torch==2.13.0`，而它的 macOS wheel 还
要求 macOS 14 或更新。在 macOS 上，把下面的 `python3 -m venv .venv` 换成
`uv venv --seed --python 3.12 .venv`（[uv](https://docs.astral.sh/uv/)），或先
`brew install python@3.12` 再用 `python3.12 -m venv .venv`。

```bash
git clone https://github.com/infinigence/EvoInf-EvoEngine.git
cd EvoInf-EvoEngine
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-dev.txt

python -m enginetailor.smoke        # 输出 SMOKE PASS
python -m enginetailor.substrate    # 两层真实 Llama 结构 + 合成权重，输出 SUBSTRATE CHECK PASS
python -m pytest -q                 # 需要 CUDA、MLX 或特定设备的测试会自动跳过
```

这些检查只说明代码能运行，不代表模型资格或性能结论。

## 运行模型

在 Apple silicon Mac 上，先建一次锁定的 MLX 环境（解释器版本见 [Python 版本](#python-版本)），
用快速开始环境里的 `hf` 下载固定权重，然后提问：

```bash
uv venv --python 3.14 ~/.venvs/enginetailor-mac
uv pip install --python ~/.venvs/enginetailor-mac/bin/python -r environments/requirements-mac.lock -r environments/requirements-metalinfer.txt
hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca
~/.venvs/enginetailor-mac/bin/python -m enginetailor run "What is the capital of France?"
```

默认变体 `fusion` 是 Mac campaign 优化的引擎；`--variant public` 运行未修改的 `mlx-lm`
参考实现，`--max-tokens N` 限制回答长度。这个锁文件就是 `scripts/optimize.sh` 为 Apple 目标
安装的那份，所以可以用 `ENGINETAILOR_PYTHON=~/.venvs/enginetailor-mac/bin/python` 在那里复用。

这个锁文件不含 `cryptography`；导出、发布和签名校验路径会用到它。因此该解释器无法运行
`python -m pytest -q`：收集阶段会导入 18 个依赖 `cryptography` 的测试模块，在运行任何用例
前就中止。要在该环境中跑测试，请另行安装
（`uv pip install --python ~/.venvs/enginetailor-mac/bin/python cryptography`），锁文件本身不改。

在 NVIDIA GPU 上，用[用户指南](docs/USER-GUIDE.md#install)里的 CUDA 环境，同一条命令运行
Qwen3-4B（`--variant eager` 是未优化的参考路径）：

```bash
hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c
python -m enginetailor run "What is the capital of France?"
```

## 跨引擎演示

独立的跨引擎迁移演示位于配套仓库 [`qhy991/apxinf-mario-demo`](https://github.com/qhy991/apxinf-mario-demo)：
演示将 EvoEngine 中验证过的优化移植到独立的 Metal 运行时
[`qhy991/apxinf-metal`](https://github.com/qhy991/apxinf-metal)（`clef-decide-server`）中，
在 Apple Silicon 本机通过三题视觉问答驱动 Super Mario Bros. World 1-1（一条命令 `./run.sh` 启动，
仓库不含 ROM 或权重）。在 Apple M1 Pro 上，单请求延迟从 `reference` 的 **2458 ms** 降至
`auto` 的 **1853 ms** 与 `gpu-ane-columns` 的 **1446 ms**（加速 1.70×）。

## 使用

先在 [`targets/`](targets/) 选定**目标（target）**：模型、设备、精度、负载和验收标准。
同一目标可以跑多轮**优化（campaign）**，每轮有独立预算。每次实验是一个**任务（task）**，
Manager 根据[任务模板](tasks/) 把草稿写到 `campaigns/<name>/tasks/<slug>.md`。
实验结束后，在本地 `runs/<slug>/RESULT.md` 查看结论。
主仓保留验收通过的模型实现、复现所需的目标配置与[优化配方](recipes/INDEX.md)。逐次报告和原始测量只在[本地归档](docs/ARCHIVE.md)。

### 复现论文目标

```bash
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json --check   # 只检查环境、设备和权重
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json --agent codex
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json --agent claude
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json --agent agy
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json --agent-profile ~/.config/enginetailor/agents.json
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json --status  # 查看进度
```

<details>
<summary><b>启动前的准备</b></summary>

1. 安装 tmux 与至少一个支持的编码 Agent CLI 并登录：
   - **`codex`**（支持 Goal 模式的 Codex CLI；默认后端，默认 `--model gpt-6.1-sol`、`--effort xhigh`，论文使用 `gpt-5.6-sol`）
   - **`claude`**（Claude Code CLI；`--agent claude`，默认 `--model claude-opus-5-5[1m]`）
   - **`agy`**（Antigravity CLI；`--agent agy`，默认 `--model gemini-4-neon-high`）
   - 新任务模板默认使用 [EvoKernel 的 Hiker 调度器](orchestrate/campaign/README.md#hiker-workers)，每轮运行一个 Codex Goal。首次派发前请配置 Hiker 的 Python 环境。
   - **异构 Agent 池与 Humanize（`hmz`）**：通过 `--agent-profile /abs/path/to/agents.json`（仓库外的私有 schema-1 配置，凭据使用 `0600` 权限 `env_file`）为 `manager`、`worker` 及多角色 [Humanize（`hmz`）](docs/HUMANIZE-EXECUTOR.md) 流程分配不同模型与后端。
2. 安装 uv。launcher 会按配置自动建锁定的 Python 环境，解释器版本见
   [Python 版本](#python-版本)，`--check` 会打印它实际使用的解释器。如果用
   `ENGINETAILOR_PYTHON` 指定自己的环境（例如 [运行模型](#运行模型)里建的那个），
   Python 版本和每个包都必须与锁文件一致。
3. 按配置里的 `revision` 下载权重，`hf` 命令随 `requirements.txt` 安装：

   ```bash
   hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca  # Apple 目标
   hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c   # SM100 目标
   ```

4. 运行 `--check`。launcher 逐字比对设备型号和显存；不一致时，它会列出目标目录里所有锁定该设备
   的文件，以及应当写入的 `"hardware"` 值。

5. 提交修改。campaign 只能从干净的 `main` 上启动。当前不在 `main`、有未提交的修改或找不到
   Codex CLI 时，`--check` 会给出警告。

SM100 目标支持两种资源模式：`experiment.json` 使用站点 GPU 租约 broker（`resources.mode: broker`），
而 [`experiment-local.json`](targets/qwen3-4b-sm100-b1-bf16-pp4k8k-tg128/experiment-local.json) 使用本地文件锁
（`resources.mode: lock`），适合没有 `gpu-run` broker 的独占单卡 NVIDIA 机器。重新启动会接着原 campaign 跑；改了 `--model`、`--effort` 或预算要换
一个 `--name`，之后 `--status` 也要带同一个 `--name`。

</details>

### 优化你自己的目标

先准备一份能正确运行的基线实现，并确定如何判断输出是否正确。EvoEngine 的智能体搜索更快的实现，
独立的验证程序逐一对照基线检查候选方案。

1. **接入模型**：在 `main` 的一个分支上复制 [`tasks/TEMPLATE.bringup.md`](tasks/TEMPLATE.bringup.md)，
   完成环境检查、oracle、gate、与 HF 参考实现的独立交叉验证、基线测量和 profile。这一阶段
   由你本人执行或紧密监督，因为 Agent 不能编写评判它们的 gate。
2. **补齐启动所需内容**（见下表），配置里写 `"source": {"kind": "existing", "ref": "main"}`。
3. **审阅并合并**到 `main`。
4. **先 `--check` 再启动**：`bash scripts/optimize.sh --config targets/<target-id>/<name>.json`。
5. **用 `--status` 跟踪**。所有结果（包括失败）都会归档；预算用完后按
   [TARGET-LIFECYCLE.md](docs/TARGET-LIFECYCLE.md) 验证并晋升最终源码。

<details>
<summary><b>需要准备的内容</b></summary>

| 准备项 | 内容 | 位置 |
|---|---|---|
| 启动配置 | schema 2：模型 repo、revision 和 manifest 哈希、设备型号和显存、负载形状、预算、适配器、Python 版本、资源模式、问题集、intake。字段说明见 [PORTABLE-EXPERIMENTS.md](docs/reproduction/PORTABLE-EXPERIMENTS.md) | `targets/<target-id>/<name>.json` |
| Objective | 优化指标和方向、可接受的收益门槛、gate 和 benchmark 命令、允许 Agent 改动的范围。从 `campaigns/templates/OBJECTIVE.example.md` 开始 | `targets/<target-id>/OBJECTIVE.md` |
| 权重 | 固定 revision 的完整 HF snapshot，含 tokenizer | HF 缓存或 `--snapshot` |
| 环境锁 | 精确到 `name==version` 的依赖 | `targets/<target-id>/requirements.lock` |
| 基线模型 | 未优化但正确的 forward，即冻结的 oracle | `enginetailor/models/<family>/model.py` |
| Gate | 对比候选与 oracle，只输出一行 `GATE PASS` 或 `GATE FAIL`；加 `--negative-control` 时故意破坏输入，必须输出 `CONTROL PASS` | `enginetailor/models/<family>/gate.py` |
| Benchmark | 多次测量并保留全部样本 | `enginetailor/models/<family>/bench.py` |
| 真实问题集 | 你服务的语言的问题，优化前后的回答含义必须一致 | `targets/<target-id>/questions.json` |
| Ecosystem intake | 对该模型和设备上已有引擎与算子的调研，格式见 [ECOSYSTEM-INTAKE.md](docs/ECOSYSTEM-INTAKE.md) | `targets/<target-id>/ecosystem/` |
| 启动适配器 | 校验配置、检查设备、解析权重 | `targets/<target-id>/adapter.py`，或 `orchestrate/experiment_adapters/` 里经过评审的条目 |
| 语义运行时 | 在真实问题上运行原始实现和候选 | `orchestrate/semantic_compare.py` 中新增一个 runtime |
| 模型族 manifest | 一个 `MANIFEST`，写明该模型族的 gate、冻结的 oracle 函数、受保护路径和模型加载器。gate 注册表、guard、变更策略、导出器和运行时注册表都从这里读，不用改任何中央表。可以照抄 `enginetailor/models/llama/family.py` | `enginetailor/models/<family>/family.py` |
| Agent 环境 | 加速器所在机器上的 tmux 和已登录的 `codex` / `claude` / `agy` CLI（或 `--agent-profile`） | 你的 shell |

`enginetailor/models/llama/` 是最小的完整模型家族；两个 Qwen3 示例展示了其余每一项，
它们的适配器是 `mlx_qwen3` 和 `cuda_qwen3`。

</details>

<details>
<summary><b>最小基座 <code>base</code></b></summary>

两种基座都从已提交的 `main` 生成。先预览，命令不会改动分支：

```bash
bash scripts/make_base.sh --check --source-ref HEAD
bash scripts/make_base.sh --profile metal --check --source-ref HEAD
```

`base` 保留通用方法和 Llama。`base-metal` 额外包含 MLX、Clef、Inkling-2、MiniMax-H3、Muse Glimmer 验收工具和分析工具。
两个基座都由审核后的 `main` 生成。使用前请先读[分支说明](docs/TARGET-LIFECYCLE.md#metal)。

</details>

## 文档

- [文档索引](docs/README.md)
- [用户指南](docs/USER-GUIDE.md)
- [Humanize 执行器与 Agent 池](docs/HUMANIZE-EXECUTOR.md)
- [迁移优化到其他引擎](docs/PORT-AN-OPTIMIZATION.md)：以 Inkling 移植到 ApxInf 为例
- [启动配置字段说明](docs/reproduction/PORTABLE-EXPERIMENTS.md)
- [目标生命周期](docs/TARGET-LIFECYCLE.md)
- [AGENTS.md](AGENTS.md)：Agent 遵守的规则，修改验收面前请先阅读

## 致谢与许可

感谢 [Humanize](https://github.com/humanfia/humanize) 团队提供 `hmz` SDK。EvoEngine 用它[协调不同角色的智能体](docs/HUMANIZE-EXECUTOR.md)，并独立验证正确性和性能。

感谢 SGLang、DeepGEMM、LeRobot、openpi、Transformers、Open Oasis、h3.c、oMLX、MLX 和 MLX-VLM 等项目的作者。部分 CUDA 内核还使用 CUTLASS 头文件。具体来源、改动与数据集署名见 [NOTICE](NOTICE)。

EvoEngine 采用 [Apache License 2.0](LICENSE)。第三方代码和数据保留各自的许可。使用或再分发模型权重和数据集时，请另行核对对应条款。

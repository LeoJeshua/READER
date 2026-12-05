# READER 🔍

**Dynamic LLM Provenance from Query-Varying Interactions**

[English](README.md) | [简体中文](README_zh-CN.md)

[🏠 项目主页](https://leojeshua.github.io/READER/) · [📄 预印本](https://arxiv.org/abs/2606.10794) · [🌐 Model Provenance Atlas](https://leojeshua.github.io/READER-Atlas/) · [🧪 复现指南](configs/paper/README.md)

READER 研究如何从 query-varying 的黑盒交互中识别已注册的来源大模型。冻结的代理 LLM 读取用户查询与响应（UR），或仅响应（R），将 response-token 激活轨迹编码为紧凑的频域指纹，再由轻量级线性探针产生来源证据。Bayesian Evidence Accumulation 可以在不同查询预算下持续累积多次交互的判断。

## ✨ 核心特点

- **动态溯源：** 直接处理自然变化的查询，无需在推理时使用固定诊断问题集。
- **时序指纹：** 长度归一化 DCT-II 从完整 response-token 轨迹中提取互补的 DC 与 AC 证据。
- **轻量注册：** 代理模型全程冻结，只训练面向候选模型集合的线性来源探针。
- **弹性证据预算：** 同一个探针适用于任意可用的查询数量 `K`。
- **统一模型表征：** 同一频域指纹还支持静态关系分析、模型生态几何与跨域诊断。

## 🧠 方法概览

1. **读取交互：** 冻结的代理模型按所选 UR 或 R 形式处理输入，并在选定层提取隐藏状态。
2. **构造指纹：** 正交 DCT-II 使用 DC–AC 表征概括完整的 response-token 轨迹。
3. **解码证据：** fold-local 线性探针将单条指纹映射为候选来源证据。
4. **累积判断：** Bayesian Evidence Accumulation 随查询预算增加聚合多条响应。

标准管线使用全部响应 token 和 full-rank DC–AC 指纹，不采用 PCA、GRP 或 SVD。

## 📦 发布内容

| 组成 | 规模与协议 |
|---|---|
| **READER-Bench** | 发布于 [Hugging Face Hub](https://huggingface.co/datasets/LeoJeshua/READER-Bench) 的 Parquet 数据集：165 个来源的 99,000 条 Agent 与 Math 响应 |
| **READER-Bench-Shift** | 发布于 [Hugging Face Hub](https://huggingface.co/datasets/LeoJeshua/READER-Bench-Shift) 的第二个 Parquet 数据集：30 个登记来源的 54,000 条响应，包括 Agent、Math 与各部署偏移条件 |
| **数据划分** | `train` 为每个来源 400 条 Agent prompts；`test` 为其余 100 条 Agent prompts 和其他全部测试条件，两者没有重复的 prompt |
| **候选集** | `100-way`：READER-Bench 中登记的来源。`30-way`：READER-Bench-Shift 的来源 |
| **未知来源** | READER-Bench 中另外 65 个来源，只用于检验对未登记来源的拒答 |
| **查询预算** | `K ∈ {1, 5, 10, 20, 50, 100}` |
| **压力测试** | 受控响应长度、无重训 Math 迁移，以及部署偏移（领域、温度、系统提示词、多轮对话） |
| **Bench-A-derived** | 发布于 [Hugging Face Hub](https://huggingface.co/datasets/LeoJeshua/Bench-A-derived) 的第三个 Parquet 数据集：pair、model-disjoint 与 family-disjoint 静态关系协议 |
| **开销** | 每次运行在给出准确率的同时记录提取耗时、训练耗时和参数量 |
| **报告工具** | 从已完成的实验生成报告、表格和图形 |

仓库只包含代码，全部 prompt 和响应来自这三个数据集。仓库还提供适用于 OpenAI-compatible API 的 MMLU-Pro 评测器，MMLU-Pro 题目需从其原始发布处获取。公开文件不包含密钥、私有端点、模型权重、集群路径或调度命令。

## 🚀 快速开始

环境要求为 Python 3.10 或更高版本。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[plots,dev]'
```

复现 DNA 方法 时安装额外的 sentence-encoder 依赖：

```bash
pip install -e '.[encoders,plots,dev]'
```

代理特征提取需要 CUDA 设备以及对应 Hugging Face checkpoint 的访问权限。指纹提取完成后，评测阶段可使用 CPU 或 CUDA。

### 下载并校验数据

```bash
provenance data download                 # 把三个数据集镜像到 data/ 下
provenance data --data-root data validate --full
PYTHONPATH=src python tools/validate_release.py --full-data
pytest
```

`provenance run` 首次使用时也会自动下载所需的数据集。校验覆盖镜像数据的每条记录及其校验和、候选集、软链接和发布边界。

## 🧪 复现实验

从[统一输入协议复现指南](configs/paper/README.md)开始。方法比较分别组织为
**UR** 和 **R** 两组，各组使用相同数据、来源集合、划分和查询预算。
Agent 任务的所有已实现方法都有成对 UR/R 配置；Bench-A 的 READER、DNA 也提供
两种形式，MPT 和 PhyloLM 纳入 R 组。指南列出了全部 42 套可执行配置。
UR 是论文采用的输入形式，也是默认值：运行配置未写 `input_form`、`workflows/` 脚本未给
`--input-form` 时，读取用户查询与响应。

### Agent 任务的动态溯源

使用 Qwen3.5-9B 代理运行标准 100-way 实验：

```bash
provenance run --config configs/runs/reader-agent-ur.yaml
provenance run --config configs/runs/reader-agent-r.yaml
```

默认在 `train` 划分上拟合探针，在 `test` 划分上评测。输出位于 `private/outputs/agent/100-way/closed_set_multiclass/dynamic/reader/qwen35_9b/ur/`，包括指纹、拟合好的探针、测试集来源证据和完整查询预算报告。已有指纹时使用 `provenance run --run-dir 实验目录 --device cpu` 读取原始配置并继续评估。把配置中的 `dataset.variant` 设为 `30-way` 则改为登记 READER-Bench-Shift 的来源。R 的产物位于对应的 `r/` 目录。

每份报告的 `cost` 部分给出该次运行实测的计算开销：每条响应的指纹提取耗时和实际参与计算的参数量、训练参数量、训练耗时，以及由此得到的每条响应审计耗时。`provenance report` 会把这些数值和准确率一起导出。

论文报告的是全部 500 条 Agent prompts 上按 prompt 分组的五折结果。发布的 `test` 划分就是其中第一折，因此同一套代码可以复现该协议：

```bash
provenance run --config configs/runs/reader-agent-ur.yaml --split cross_validation --stage evaluate
```

交叉验证的报告保存在 `cross_validation/` 子目录，并复用默认运行的指纹。尚无指纹时去掉 `--stage evaluate`。

### 选择读取层

```bash
python workflows/layer_scan.py --input-form ur --proxy-tag qwen35_9b --stage extract
python workflows/layer_scan.py --input-form ur --proxy-tag qwen35_9b --stage select
```

每个代理模型只读取一层，该层按论文的做法在训练集内部选出：`train` 划分的 prompts 保留原有的四折，在每个 Transformer 层上用三折拟合 DC–AC 探针、第四折验证，取平均验证准确率最高的层；`test` 划分不参与选择。[`configs/methods/`](configs/methods/) 中的 `layer` 就是在 `100-way` 候选集上这样选出的结果，因此 `provenance run` 只需前向计算到该层。两种输入形式各选一次（`--input-form ur` 与 `--input-form r`），预设中写作 `layer: {ur: ..., r: ...}`。换用其他代理模型或候选集时，运行上面两条命令，再把选出的层写入对应的方法预设。加 `--split cross_validation` 则给出每一折训练集各自选出的层。

### Math：未见领域

```bash
provenance math --config configs/runs/reader-agent-ur.yaml
```

该命令接受与 `provenance run` 相同的预设，支持 READER、DNA、LLMmap 和 DeBERTa，并要求对应的运行已经完成。它用已保存的探针或检查点为登记来源的 Math 响应打分，不重新训练。加 `--split cross_validation` 则用论文协议的五个折模型打分并报告其均值。报告写入运行目录下的 `math/report.json`，`provenance report` 导出时这些行的数据集记为 `math`。

### 无重训压力测试

```bash
python workflows/stress_tests.py --input-form ur \
  --proxy-tag qwen35_9b \
  --variant 100-way \
  --condition all \
  --stage all \
  --device cuda \
  --early-exit
```

压力测试复用上面登记运行的探针；加 `--split cross_validation` 则复用五折探针。其中的 `math` 条件就是 READER 的 `provenance math`：两者共用运行目录里保存的 Math 指纹，只提取一次。

### 部署偏移

```bash
python workflows/shift.py --input-form ur --proxy-tag qwen35_9b --device cuda
```

READER-Bench-Shift 的 `30-way` 来源的探针只在其 `train` 划分上拟合，然后不重训地在留出的 Agent prompts、Math、Medical、Physics 问题、温度 1.0、中性文风系统提示词和五轮对话上评测。报告同时包含混合领域训练集的结果，每种训练集都是每个来源 400 条响应。

### 未知来源拒答

```bash
provenance open-set --config configs/runs/reader-agent-ur.yaml
```

该命令使用与 `provenance run` 相同的配置，支持 READER、DNA、LLMmap 和 DeBERTa。分类器在登记来源上训练，拒答阈值用留出的 prompts 和 25 个未知来源校准，最后在测试 prompts 上结合另外 40 个未知来源报告接受率、拒绝率和归因准确率。此前运行得到的登记来源指纹会被复用。`--split cross_validation` 会在五折上轮换测试、校准和训练 prompts，对应论文报告的协议。

### 静态关系评测

```bash
python workflows/bench_a.py --config configs/paper/bench-a/*-ur.yaml configs/paper/bench-a/*-r.yaml
```

读取层统一定义在 [`configs/methods/`](configs/methods/)，代理目录只引用这些配置；Bench-A-derived 读取同一输入形式在 Agent 任务上选出的层。两类任务共享相同的 DC–AC 指纹构造。

## 📈 分析与论文产物

```bash
python workflows/input_ablation.py --config configs/runs/reader-agent-ur.yaml
python workflows/layer_scan.py --input-form ur --proxy-tag qwen35_9b --stage evaluate

MPLCONFIGDIR=private/cache/matplotlib provenance paper-report \
  --root private/outputs \
  --capabilities configs/capabilities.yaml \
  --output-dir private/outputs/paper
```

`provenance paper-report` 可重新生成归因、压力测试、分量、层与能力相关性图表。输出目录同时包含 train/test 和交叉验证运行时需要用 `--split` 指定其一。逐层扫描和时序对照同样默认使用 train/test 划分，并支持 `--split cross_validation`。`provenance confusion`、`provenance geometry` 和 `provenance statistics` 分别提供 out-of-fold 混淆分析、模型几何以及 bootstrap、sign-flip 和 Holm 校正统计。

可执行配置和评估协议见 [`configs/paper/README.md`](configs/paper/README.md)。绘图直接读取已完成的实验报告，可通过 `--root` 指定目录。

## 🗂️ 仓库结构

```text
configs/                  模型 roster 与实验配置
data/                     三个数据集的本地镜像，由 `provenance data download` 创建
src/llm_api_provenance/    数值核心与实验入口
workflows/                端到端实验编排
tests/                    单元与集成测试
tools/                    发布校验工具
benchmarks/mmlu_pro/       OpenAI-compatible MMLU-Pro 评测
docs/                     静态项目展示页
```

独立的 [Model Provenance Atlas](https://leojeshua.github.io/READER-Atlas/) 支持交互式查看不同代理、方法与领域下的模型指纹几何。

## 📄 数据与许可

代码采用 [MIT License](LICENSE)。Prompt 和 response 数据用于研究复现，并继续受对应模型及服务提供方条款约束。[READER-Bench](https://huggingface.co/datasets/LeoJeshua/READER-Bench)、[READER-Bench-Shift](https://huggingface.co/datasets/LeoJeshua/READER-Bench-Shift) 和 [Bench-A-derived](https://huggingface.co/datasets/LeoJeshua/Bench-A-derived) 通过 Hugging Face Hub 分发，数据说明见各自的数据集页面；镜像与校验方法见 [`data/README.md`](data/README.md)。

## 📝 引用

```bibtex
@misc{liu2026reader,
  title         = {READER: Dynamic LLM Provenance from Query-Varying Interactions},
  author        = {Liu, Jiaxu and Mu, Sunnan and Huang, Dong and Wang, Liuyin and Shao, Jing and Zhang, Jie},
  year          = {2026},
  eprint        = {2606.10794},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  doi           = {10.48550/arXiv.2606.10794}
}
```

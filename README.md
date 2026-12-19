# 对话问答回避检测的跨场景迁移与数据效率分析

自然语言处理期末大作业。主任务基于 QEvasion 复现回答清晰度（response clarity）三分类：Clear Reply / Ambivalent / Clear Non-Reply；迁移任务为 QNLI（question + sentence → entailment / not_entailment）；扩展任务为数据效率（10% / 30% / 100%，5 个随机种子）；附加探索为置信度门控的非对称级联与双视图概率融合（采用训练集分组交叉验证选择超参数，测试集只评估一次）。

## 目录结构

```
实验代码/
├── common.py              # 标签映射、字段适配器、评价指标、bootstrap、预测输出
├── run_experiment.py      # 主实验：EDA、多数类基线、TF-IDF+LR、冻结 E5-small+LR
├── run_transfer.py        # 迁移实验：QNLI 直接迁移/适配训练 + 数据效率（5 seeds）
├── run_innovation.py      # 附加探索：置信度门控级联 + 双视图概率融合（OOF 选择）
├── demo.py                # 命令行交互测试：输入问题与回答，查看基分类器、验证器与融合结果
├── app.py                 # 可视化检验平台（Streamlit）：指标复核、样本浏览、实时判定、图表
├── requirements.txt
├── outputs/               # 指标、预测文件（含概率）、日志
└── figures/               # 报告图表
```

## 环境与复现

```bash
export HF_ENDPOINT=https://hf-mirror.com
pip install -r requirements.txt

python run_experiment.py     # 主实验（QEvasion）
python run_transfer.py       # 迁移 + 数据效率扩展（QNLI）
python run_innovation.py     # 附加探索（5 折分组交叉验证）
python demo.py               # 命令行交互测试
streamlit run app.py         # 可视化检验平台（浏览器打开 http://localhost:8501）
```

实验环境：Windows 11、Python 3.14（Anaconda）、PyTorch 2.14（CUDA 13.2，RTX 5060 Laptop GPU）、scikit-learn 1.9、sentence-transformers 6.3。随机种子固定为 42；数据效率与交叉验证使用 42–46。

## 可视化检验平台（app.py）

`app.py` 用 Streamlit 把 `outputs/` 里的预测文件、指标 JSON 与 `figures/` 图表组织成可交互页面，用于独立检验报告中的每个数字：

- **总览**：主任务、迁移与数据效率的核心指标。
- **指标复核**：选择模型后从 `predictions_*.csv` 重算 Accuracy、Macro-F1、类别级指标与混淆矩阵，与 `metrics.json` / `innovation_metrics.json` 逐项对比；可现场重训 TF-IDF 三个配置与 E5 编码并对比（实测差异均为 0.0000）。
- **样本浏览**：按真实/预测标签、置信度、关键词筛选 308 条测试样本，查看全文与三类概率。
- **实时判定**：输入英文问题与回答，查看基分类器、验证器、概率融合与级联规则的概率和判定。
- **图表查看 / 迁移与数据效率 / 使用说明**。

启动：`streamlit run app.py`（需 streamlit、plotly，Anaconda 环境已装）。

## 数据集

- 主任务：`ailsntua/QEvasion`（https://huggingface.co/datasets/ailsntua/QEvasion），官方 train 3448 条、test 308 条。
- 迁移任务：`nyu-mll/glue` 的 `qnli` 子集；官方 test 无公开标签，使用 validation 抽样 800 条作为评估集，train 抽样 4000 条作为训练集。
- 参考论文：Thomas et al. (2024), “I Never Said That”: A Dataset, Taxonomy and Baselines on Response Clarity Classification, Findings of EMNLP 2024.

## 主要结果

主任务（QEvasion 测试集 308 条；方括号为 Macro-F1 的 1000 次 bootstrap 95% 置信区间）：

| 模型 | Accuracy | Macro-F1 | 95% CI |
|------|----------|----------|--------|
| 多数类基线 | 0.6688 | 0.2672 | [0.254, 0.279] |
| TF-IDF（unigram，无类别权重） | 0.6753 | 0.3893 | [0.314, 0.466] |
| TF-IDF（unigram，balanced） | 0.5195 | 0.4147 | [0.347, 0.481] |
| TF-IDF（unigram+bigram，balanced） | 0.5325 | 0.4486 | [0.374, 0.517] |
| 冻结 E5-small + LR | 0.5519 | 0.4537 | [0.386, 0.523] |

迁移任务（QNLI 验证集 800 条）：

| 实验设置 | Accuracy | Macro-F1 | 95% CI |
|----------|----------|----------|--------|
| QNLI 多数类基线 | 0.5075 | 0.3367 | [0.322, 0.351] |
| 直接迁移（源域词表） | 0.5463 | 0.5459 | [0.514, 0.585] |
| 适配后训练（目标域词表） | 0.5750 | 0.5728 | [0.540, 0.608] |
| 冻结 E5-small + LR | 0.6475 | 0.6469 | [0.612, 0.680] |

数据效率（QNLI，5 个随机种子，均值 ± 标准差）：

| 训练比例 | 样本数 | TF-IDF Macro-F1 | E5 Macro-F1 |
|----------|--------|-----------------|-------------|
| 10% | 400 | 0.5370 ± 0.0182 | 0.5605 ± 0.0135 |
| 30% | 1200 | 0.5586 ± 0.0083 | 0.6074 ± 0.0126 |
| 100% | 4000 | 0.5728 ± 0.0000 | 0.6469 ± 0.0000 |

附加探索（QEvasion 测试集，训练集 5 折分组交叉验证选规则与阈值）：

| 方法 | Accuracy | Macro-F1 | 说明 |
|------|----------|----------|------|
| 基分类器（E5-small + LR） | 0.5519 | 0.4537 | — |
| 验证器（TF-IDF + LR） | 0.5325 | 0.4486 | — |
| 置信度门控级联（τ=0.5） | 0.5260 | 0.4400 | Δ=-1.37 pt，95% CI [-0.071, 0.047] |
| 双视图概率融合（w=0.25） | 0.5519 | 0.4595 | Δ=+0.58 pt，95% CI [-0.048, 0.057] |

结论：在轻量模型上，AsymVerify 的硬规则级联未带来显著增益；概率融合仅有微弱且不显著的改善。级联的可迁移性取决于验证器是否强于基分类器以及置信度是否可靠。

## 输出文件

- `outputs/metrics.json`：主实验指标、混淆矩阵、同源采访分组结果。
- `outputs/transfer_metrics.json`：迁移与数据效率的均值、标准差、逐次运行结果。
- `outputs/innovation_metrics.json`：袋外选择网格、测试结果、规则对照。
- `outputs/predictions_*.csv`：每个样本的 `gold`、`prediction`、`confidence` 与三类概率。
- `outputs/run_log.txt`、`transfer_log.txt`、`innovation_log.txt`：完整运行日志。
- `figures/fig1`–`fig10`：报告图表。

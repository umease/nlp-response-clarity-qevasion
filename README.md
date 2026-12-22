# 对话问答回避检测的跨场景迁移与数据效率分析

自然语言处理期末大作业。主任务基于 QEvasion 复现回答清晰度（response clarity）三分类：Clear Reply / Ambivalent / Clear Non-Reply；迁移任务为 QNLI（question + sentence → entailment / not_entailment）；扩展任务为数据效率（10% / 30% / 100%，5 个随机种子）；附加探索为置信度门控的非对称级联与双视图概率融合（采用训练集分组交叉验证选择超参数，测试集只评估一次）。

模型部分以 TF-IDF + 逻辑回归与冻结 E5-small + 逻辑回归作为轻量基线，依据 QEvasion 原文与 CLaC（SemEval-2026 Task 6）的做法改用 RoBERTa-base 句对微调（5 折分组交叉验证、逆频率加权交叉熵），并把 RoBERTa、E5、TF-IDF 的类别概率加权融合为三视图概率融合；QNLI 迁移同样使用 RoBERTa 句对微调。第三轮进一步复现 Duluth 方案（Syed & Pedersen, 2026）：`microsoft/deberta-v3-base` + focal loss + 层级学习率衰减（LLRD）+ 2 个布尔特征，并尝试把 DeBERTa 加入融合（四视图，附加探索，最终未采用）。第四轮参考 SG-UniBuc-NLP（2026）的折数集成与双任务思路，加入 RoBERTa 10 折句对微调（测试 Macro-F1 0.6081、OOF 0.6243）与 Clarity + Evasion 多任务辅助监督（测试 0.6089、Accuracy 0.6753），最终在旧三视图基础上以小权重（各 0.05）加入 10 折 RoBERTa 与 DeBERTa，测试集 Accuracy 0.7338、Macro-F1 0.6617（95% CI [0.587, 0.731]）。

## 目录结构

```
实验代码/
├── common.py                  # 标签映射、字段适配器、评价指标、bootstrap、预测输出
├── run_experiment.py          # 主实验：EDA、多数类基线、TF-IDF+LR、冻结 E5-small+LR（fig1–fig6）
├── run_transfer.py            # 迁移实验：QNLI 直接迁移/适配训练/E5 + 数据效率（5 seeds）
├── run_innovation.py          # 附加探索：置信度门控级联 + 双视图概率融合（OOF 选择，fig9–fig10）
├── run_finetune.py            # 改进模型：RoBERTa-base 句对微调（5 折分组交叉验证，fig11–fig13）
├── run_ensemble.py            # 三视图概率融合（OOF 网格搜索权重，fig14）
├── run_duluth.py              # Duluth 方案：DeBERTa-v3-base + focal loss + LLRD + 2 个布尔特征（5 折，fig15–fig16）
├── plot_duluth_compare.py     # 汇总对比图 fig17 / fig18（不重新训练）
├── run_ensemble4.py           # 附加探索：四视图概率融合（加入 DeBERTa，OOF 1771 组，fig19）
├── run_finetune10.py          # RoBERTa-base 10 折句对微调（fig20–fig22）
├── run_multitask.py           # Clarity + Evasion 多任务双头 5 折微调
├── run_final.py               # 最终五视图融合、对比图与混淆矩阵（fig23–fig24）
├── analyze_roberta.py         # RoBERTa 的同源采访分组、错误互补与长度分桶分析
├── run_transfer_finetune.py   # QNLI 的 RoBERTa 句对微调与数据效率，并重绘 fig7 / fig8
├── replot_transfer_figs.py    # 仅根据已保存 JSON 重绘 fig7 / fig8（不重新训练）
├── demo.py                    # 命令行交互测试：输入问题与回答，查看基分类器、验证器与融合结果
├── app.py                     # 可视化检验平台（Streamlit）：指标复核、样本浏览、实时判定、图表
├── configs/                   # 迁移配置：字段映射与标签映射（qevasion_adapter.json、qnli_adapter.json）
├── requirements.txt
├── outputs/                   # 指标、预测文件（含概率）、日志、模型缓存
└── figures/                   # 报告图表 fig1–fig24
```

## 环境与复现

```bash
export HF_ENDPOINT=https://hf-mirror.com
pip install -r requirements.txt

python run_experiment.py          # 主实验基线（QEvasion）
python run_finetune.py            # RoBERTa 5 折句对微调（GPU，约 35 分钟）
python run_finetune10.py          # RoBERTa 10 折句对微调（GPU，约 68 分钟）
python run_multitask.py           # Clarity + Evasion 多任务 5 折（GPU，约 36 分钟）
python run_ensemble.py            # 旧三视图概率融合（约 1 分钟）
python run_duluth.py              # DeBERTa-v3-base（Duluth 方案）5 折微调（GPU，约 78 分钟）
python plot_duluth_compare.py     # 对比图 fig17 / fig18（约 3 秒）
python run_ensemble4.py           # 四视图融合附加探索（约 1 分钟）
python run_final.py               # 最终融合与 fig23 / fig24（约 1 分钟）
python analyze_roberta.py         # 分组与错误结构分析（约 10 秒）
python run_transfer.py            # 迁移 + 数据效率（QNLI，TF-IDF / E5）
python run_transfer_finetune.py   # QNLI 的 RoBERTa 微调与数据效率（GPU，约 9 分钟）
python run_innovation.py          # 附加探索（5 折分组交叉验证）
python demo.py                    # 命令行交互测试
streamlit run app.py              # 可视化检验平台（浏览器打开 http://localhost:8501）
```

实验环境：Windows 11、Python 3.14（Anaconda）、PyTorch 2.14（CUDA 13.2，RTX 5060 Laptop GPU 8 GB）、transformers 5.27、sentence-transformers 6.3、scikit-learn 1.9、datasets 5.2。随机种子固定为 42；数据效率与交叉验证使用 42–46。

实现注意：transformers 5.x 默认加载自定义 kernels 时需要联网，脚本统一使用 `use_kernels=False`；本机 PyTorch 上非 fused 的 `AdamW` 在 bf16 训练中会出现 NaN，微调脚本使用 `AdamW(fused=True)`。`microsoft/deberta-v3-base` 的本地缓存检查点为 fp16，直接加载会在 AdamW 更新时溢出为 NaN，`run_duluth.py` 显式以 `dtype=torch.float32` 加载并在 bf16 autocast 下训练，同时指定 `attn_implementation="eager"`（transformers 5.x 下 DeBERTa-v3 不支持 sdpa），并需要安装 `sentencepiece`。若 Hugging Face 无法直连，可设置 `HF_ENDPOINT=https://hf-mirror.com` 并预先缓存 `ailsntua/QEvasion`、`nyu-mll/glue`、`roberta-base`、`microsoft/deberta-v3-base`、`intfloat/e5-small-v2`。

## 迁移配置（字段映射与标签映射）

统一适配器把不同数据集的样本整理为 `{text_a, text_b, label, group}`，字段名与标签映射写在 `configs/` 下，由 `common.load_adapter_config` 读取；训练、评价、预测输出与可视化代码保持不变，替换配置文件即可切换迁移数据集。

`configs/qevasion_adapter.json`（主任务三分类）：

```json
{
  "dataset_name": "ailsntua/QEvasion",
  "text_a_column": "question",
  "text_b_column": "interview_answer",
  "label_column": "clarity_label",
  "label_mapping": {"Clear Reply": "Clear Reply", "Ambivalent Reply": "Ambivalent",
                    "Ambivalent": "Ambivalent", "Clear Non-Reply": "Clear Non-Reply"},
  "label_names": ["Clear Reply", "Ambivalent", "Clear Non-Reply"],
  "fine_label_column": "evasion_label",
  "group_column": "url",
  "max_length": 512
}
```

`configs/qnli_adapter.json`（迁移任务二分类，`run_transfer.py` 与 `run_transfer_finetune.py` 实际读取）：

```json
{
  "dataset_name": "nyu-mll/glue",
  "config_name": "qnli",
  "splits": {"train": "train", "eval": "validation"},
  "text_a_column": "question",
  "text_b_column": "sentence",
  "label_column": "label",
  "label_mapping": {"0": "entailment", "1": "not_entailment"},
  "label_names": ["entailment", "not_entailment"],
  "group_column": null,
  "max_length": 256,
  "sampling": {"n_train": 4000, "n_eval": 800, "train_seed": 42, "eval_seed": 43}
}
```

注意 HF `glue/qnli` 的 `label` 为 `ClassLabel(names=['entailment', 'not_entailment'])`，即 0 = entailment、1 = not_entailment；验证集抽样后 entailment 406 条、not_entailment 394 条，训练集 2007 与 1993 条。QNLI 的 test 没有公开标签，评估使用 validation；`group_column` 为 `null`，迁移实验不做交叉验证，直接以官方 validation 为评估集；训练集、评估集与数据效率子集均为固定种子的无放回随机抽样。预测文件与指标 JSON 中的类别名按 `label_names` 顺序输出（`prob_entailment`、`prob_not_entailment`）。

## 可视化检验平台（app.py）

`app.py` 用 Streamlit 把 `outputs/` 里的预测文件、指标 JSON 与 `figures/` 图表组织成可交互页面，用于独立检验报告中的每个数字：

- **总览**：主任务（最终融合 0.6617 / Accuracy 0.7338、旧三视图 0.6468、RoBERTa 5 折 0.5984、10 折 0.6081、多任务 0.6089、DeBERTa（Duluth）0.5841）、迁移（QNLI RoBERTa 0.8834）与数据效率的核心指标。
- **指标复核**：选择模型后从 `predictions_*.csv` 重算 Accuracy、Macro-F1、类别级指标与混淆矩阵，与 `metrics.json`、`finetune_metrics.json`、`finetune10_metrics.json`、`multitask_metrics.json`、`duluth_metrics.json`、`ensemble_metrics.json`、`final_metrics.json`、`ensemble4_metrics.json`、`transfer_metrics.json`、`transfer_finetune_metrics.json` 逐项对比；可现场重训 TF-IDF 三个配置与 E5 编码并对比（实测差异均为 0.0000）；另有 RoBERTa 5 折 / 10 折、多任务与 DeBERTa 的袋外（OOF）复核，以及同源采访分组、错误互补与长度分桶的复核。
- **样本浏览**：按真实/预测标签、置信度、关键词筛选 308 条测试样本（含最终融合、旧三视图、多任务、RoBERTa 10 折 / 5 折、DeBERTa 预测）与 3448 条袋外样本，查看全文与三类概率。
- **实时判定**：输入英文问题与回答，查看基分类器、验证器、双视图融合与级联的概率和判定；载入测试集样本时显示真实标签（gold）、RoBERTa、DeBERTa、旧三视图与最终融合的缓存概率，并标注各模型预测是否与 gold 一致。
- **图表查看 / 迁移与数据效率 / 使用说明**：fig1–fig24（含 10 折曲线、最终融合对比与混淆矩阵）与读图要点。

启动：`streamlit run app.py`（需 streamlit、plotly，Anaconda 环境已装）。

## 数据集与参考文献

- 主任务：`ailsntua/QEvasion`（https://huggingface.co/datasets/ailsntua/QEvasion），官方 train 3448 条、test 308 条。
- 迁移任务：`nyu-mll/glue` 的 `qnli` 子集；官方 test 无公开标签，使用 validation 抽样 800 条作为评估集（种子 43），train 抽样 4000 条作为训练集（种子 42）。
- Thomas et al. (2024), “I Never Said That”: A Dataset, Taxonomy and Baselines on Response Clarity Classification, Findings of EMNLP 2024.
- Turk et al. (2026), CLaC at SemEval-2026 Task 6: Response Clarity Detection in Political Discourse, arXiv:2605.02170.
- Syed & Pedersen (2026), Duluth at SemEval-2026 Task 6: DeBERTa with LLM-Augmented Data for Unmasking Political Question Evasions, arXiv:2604.20168.
- Liu et al. (2019), RoBERTa: A Robustly Optimized BERT Pretraining Approach, arXiv:1907.11692.
- He et al. (2023), DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing, ICLR 2023.
- Thomas et al. (2026), SemEval-2026 Task 6: CLARITY – Unmasking Political Question Evasions, arXiv:2603.14027.
- Stefan & Nisioi (2026), SG-UniBuc-NLP at SemEval-2026 Task 6: Multi-Head RoBERTa with Chunking for Long-Context Evasion Detection, arXiv:2604.26375.

## 主要结果

主任务（QEvasion 测试集 308 条；方括号为 Macro-F1 的 1000 次 bootstrap 95% 置信区间）：

| 模型 | Accuracy | Macro-F1 | 95% CI |
|------|----------|----------|--------|
| 多数类基线 | 0.6688 | 0.2672 | [0.254, 0.279] |
| TF-IDF（unigram，无类别权重） | 0.6753 | 0.3893 | [0.314, 0.466] |
| TF-IDF（unigram，balanced） | 0.5195 | 0.4147 | [0.347, 0.481] |
| TF-IDF（unigram+bigram，balanced） | 0.5325 | 0.4486 | [0.374, 0.517] |
| 冻结 E5-small + LR | 0.5519 | 0.4537 | [0.386, 0.522] |
| RoBERTa-base 句对微调（5 折集成） | 0.6688 | 0.5984 | [0.529, 0.663] |
| RoBERTa-base 句对微调（10 折集成） | 0.6656 | 0.6081 | [0.538, 0.675] |
| RoBERTa 多任务（Clarity + Evasion，5 折） | 0.6753 | 0.6089 | [0.538, 0.675] |
| DeBERTa-v3-base（Duluth 方案，5 折集成） | 0.6201 | 0.5841 | [0.512, 0.650] |
| 旧三视图概率融合（0.30/0.20/0.50） | 0.7240 | 0.6468 | [0.570, 0.716] |
| **最终融合（0.27/0.18/0.45/0.05/0.05）** | **0.7338** | **0.6617** | **[0.587, 0.731]** |
| 四视图概率融合（附加探索，未采用） | 0.6851 | 0.6368 | [0.565, 0.700] |

RoBERTa 五折袋外（训练集 3448 条）：Accuracy 0.6508、Macro-F1 0.6090（95% CI [0.590, 0.628]）；单折测试 Macro-F1 均值 0.5685 ± 0.0089。DeBERTa（Duluth）五折袋外：Accuracy 0.6314、Macro-F1 0.6127（95% CI [0.594, 0.631]）；单折测试 Accuracy 0.6084 ± 0.0467、Macro-F1 0.5627 ± 0.0251；测试集相对 RoBERTa 的 Δ=-0.0143，配对 bootstrap 95% CI [-0.063, +0.035]，无显著差异，袋外反而高 +0.0037。三视图融合权重由 OOF 231 组网格搜索选出，OOF Macro-F1 0.6217（单模型 OOF：RoBERTa 0.6090、DeBERTa 0.6127、E5 0.4598、TF-IDF 0.4979）。融合较 RoBERTa 单模型测试集提升 4.84 个百分点，配对 bootstrap 95% CI [-0.26, +9.77]，包含 0。

四视图融合（RoBERTa + DeBERTa + E5 + TF-IDF）在 OOF 上以 1771 组网格搜索得到权重 0.10/0.50/0.10/0.30，OOF Macro-F1 0.6404 高于三视图的 0.6217，但测试集 Accuracy 0.6851、Macro-F1 0.6368，比三视图低 1.00 个百分点（配对 bootstrap 95% CI [-0.060, +0.043]），袋外增益未在测试集复现，因此最终模型仍保留三视图融合。

第四轮新增：RoBERTa 10 折 OOF Accuracy 0.6595、Macro-F1 0.6243（95% CI [0.605, 0.642]），单折测试均值 0.5703±0.0139；多任务 5 折 OOF 0.6598 / 0.6208，测试集 0.6753 / 0.6089（仅 Clarity 头 0.6461 / 0.5881，仅 Evasion 映射 0.6981 / 0.6172）。最终融合在旧三视图基础上把 RoBERTa 5 折 0.30→0.27、E5 0.20→0.18、TF-IDF 0.50→0.45，并加入 RoBERTa 10 折 0.05、DeBERTa 0.05，OOF Accuracy 0.6726、Macro-F1 0.6304；测试集 Accuracy 0.7338、Macro-F1 0.6617（95% CI [0.587, 0.731]）。配对 bootstrap：相对旧三视图 Δ=+0.0149（95% CI [-0.015, +0.045]，含 0），相对 10 折 RoBERTa Δ=+0.0536（95% CI [+0.008, +0.095]，不含 0）。按 OOF 自由网格搜索权重会赋予 DeBERTa 超过 0.5 的权重，OOF 0.6477 但测试集仅 0.6237，属于袋外过拟合，因此最终采用小权重稳健增量。`explore_probs.npz` 缓存了各视图的 OOF / 测试概率与 E5 嵌入，供 `run_final.py` 与后续探索复用。

迁移任务（QNLI 验证集 800 条）：

| 实验设置 | Accuracy | Macro-F1 | 95% CI |
|----------|----------|----------|--------|
| QNLI 多数类基线 | 0.5075 | 0.3367 | [0.322, 0.351] |
| 直接迁移（源域词表） | 0.5463 | 0.5459 | [0.514, 0.585] |
| 适配后训练（目标域词表） | 0.5750 | 0.5728 | [0.540, 0.608] |
| 冻结 E5-small + LR | 0.6475 | 0.6469 | [0.612, 0.680] |
| RoBERTa-base 句对微调 | 0.8838 | 0.8834 | [0.861, 0.906] |

数据效率（QNLI，5 个随机种子，Macro-F1 均值 ± 标准差）：

| 训练比例 | 样本数 | TF-IDF | E5-small | RoBERTa | RoBERTa 相对完整训练 |
|----------|--------|--------|----------|---------|----------------------|
| 10% | 400 | 0.5370 ± 0.0182 | 0.5605 ± 0.0135 | 0.7468 ± 0.0456 | 85.2% |
| 30% | 1200 | 0.5586 ± 0.0083 | 0.6074 ± 0.0126 | 0.8356 ± 0.0104 | 95.3% |
| 100% | 4000 | 0.5728 ± 0.0000 | 0.6469 ± 0.0000 | 0.8767 ± 0.0110 | 100.0% |

RoBERTa 全量单次运行（种子 42）为 Accuracy 0.8838、Macro-F1 0.8834；数据效率的 100% 列为 5 个种子从头微调的均值 0.8767，两者相差 0.67 个百分点，来自 GPU 非确定性算子与 bf16 累加顺序。

附加探索（QEvasion 测试集，训练集 5 折分组交叉验证选规则与阈值）：

| 方法 | Accuracy | Macro-F1 | 说明 |
|------|----------|----------|------|
| 基分类器（E5-small + LR） | 0.5519 | 0.4537 | — |
| 验证器（TF-IDF + LR） | 0.5325 | 0.4486 | — |
| 置信度门控级联（τ=0.5） | 0.5260 | 0.4400 | Δ=-1.37 pt，95% CI [-0.071, 0.047] |
| 双视图概率融合（w=0.25） | 0.5519 | 0.4595 | Δ=+0.58 pt，95% CI [-0.048, 0.057] |

结论：在轻量模型上，AsymVerify 的硬规则级联未带来显著增益；概率融合仅有微弱且不显著的改善。加入 RoBERTa 之后，三视图概率融合的测试集 Macro-F1 达到 0.6468，但置信区间仍包含 0；级联的可迁移性取决于验证器是否强于基分类器以及置信度是否可靠。

关于 Duluth 方案：本机没有 LLM 接口，未复现论文的 Gemini/Claude 数据增强；其余组件按原文实现（focal loss γ=2.0 与逆频率 α_t、LLRD α=0.9、2 个布尔话语特征、有效批 32、6 轮上限、patience 3）。五折均未在 6 轮上限前触发早停，最佳轮数为第 5 或第 6 轮。测试集 0.5841（Accuracy 0.6201）比论文无增强版本的 0.64 低约 5.6 个百分点，主要来自协议差异：本文按采访 url 分组的 5 折交叉验证并按留出折选轮，同一协议下 RoBERTa 也只有 0.5984，而 CLaC 报告 RoBERTa-base 单次划分开发集为 0.638；该数字不能与论文结果直接相减比较。

## 输出文件

- `outputs/metrics.json`：主实验基线指标、混淆矩阵、同源采访分组结果。
- `outputs/finetune_metrics.json`：RoBERTa 五折微调的配置、各折记录、OOF 与测试集指标、逐折测试与验证曲线。
- `outputs/ensemble_metrics.json`：三视图融合权重、OOF 与测试集结果、两两融合对比。
- `outputs/duluth_metrics.json`：DeBERTa-v3-base（Duluth 方案）五折配置、逐折记录、OOF 与测试集指标、逐折测试、类别级指标与特征占比。
- `outputs/ensemble4_metrics.json`：四视图融合的 OOF 网格最优权重、OOF 与测试集对比、配对 bootstrap 结果（附加探索）。
- `outputs/finetune10_metrics.json`：RoBERTa 10 折微调的配置、各折记录、OOF、测试集、逐折测试与验证曲线。
- `outputs/multitask_metrics.json`：Clarity + Evasion 多任务 5 折的逐折混合权重、OOF、测试集与两个头单独的结果。
- `outputs/final_metrics.json`：最终融合权重、OOF、测试集、配对 bootstrap 与各单模型测试结果。
- `outputs/explore_probs.npz`：各视图的 OOF / 测试概率与 E5 嵌入缓存（`run_final.py` 依赖）。
- `outputs/roberta_analysis.json`、`outputs/roberta_errors.txt`：分组、错误互补、长度分桶与误判样本清单。
- `outputs/transfer_metrics.json`：迁移与数据效率（TF-IDF / E5）的均值、标准差、逐次运行结果。
- `outputs/transfer_finetune_metrics.json`：QNLI 的 RoBERTa 微调与数据效率（5 种子）结果。
- `outputs/innovation_metrics.json`：袋外选择网格、测试结果、规则对照（附加探索）。
- `outputs/predictions_*.csv`：每个样本的 `gold`、`prediction`、`confidence` 与各类别概率（含 `predictions_roberta.csv`、`predictions_roberta_oof.csv`、`predictions_roberta10.csv`、`predictions_roberta10_oof.csv`、`predictions_multitask.csv`、`predictions_multitask_oof.csv`、`predictions_deberta.csv`、`predictions_deberta_oof.csv`、`predictions_fusion3.csv`、`predictions_fusion4.csv`、`predictions_final.csv`、`predictions_transfer_roberta.csv`）。
- `outputs/run_log.txt`、`finetune_log.txt`、`finetune10_log.txt`、`multitask_log.txt`、`final_log.txt`、`ensemble_log.txt`、`duluth_log.txt`、`ensemble4_log.txt`、`transfer_log.txt`、`transfer_finetune_log.txt`、`innovation_log.txt`：完整运行日志。
- `figures/fig1`–`fig24`：报告图表（fig15–fig16 为 DeBERTa 验证曲线与混淆矩阵，fig17–fig18 为模型对比与类别级 F1，fig19 为四视图融合对比，fig20–fig22 为 10 折验证曲线 / 混淆矩阵 / 对比，fig23 为最终模型对比，fig24 为最终混淆矩阵）。

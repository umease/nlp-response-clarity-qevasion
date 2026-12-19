# -*- coding: utf-8 -*-
"""根据已保存的 JSON 重绘 fig7_data_efficiency.png 与 fig8_transfer_compare.png（不重新训练）。"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, "outputs")
FIG_DIR = os.path.join(BASE, "figures")
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["figure.dpi"] = 150

with open(os.path.join(OUT_DIR, "transfer_metrics.json"), encoding="utf-8") as f:
    tm = json.load(f)
with open(os.path.join(OUT_DIR, "transfer_finetune_metrics.json"), encoding="utf-8") as f:
    tf = json.load(f)
eff = tf["data_efficiency"]
res_full = tf["full"]["metrics"]

fracs = [10, 30, 100]
xpos = np.arange(len(fracs))
fig, ax = plt.subplots(figsize=(6.8, 4.1))
for model, color, marker, label in (
        ("tfidf", "#8E1440", "o", "TF-IDF + LR"),
        ("e5", "#3A6EA5", "s", "冻结 E5-small + LR")):
    means = [tm["data_efficiency"][f"{f}%"][model]["macro_f1_mean"] for f in fracs]
    stds = [tm["data_efficiency"][f"{f}%"][model]["macro_f1_std"] for f in fracs]
    ax.errorbar(xpos, means, yerr=stds, marker=marker, color=color, capsize=4,
                linewidth=1.8, markersize=6, label=label)
means = [eff[f"{f}%"]["roberta"]["macro_f1_mean"] for f in fracs]
stds = [eff[f"{f}%"]["roberta"]["macro_f1_std"] for f in fracs]
ax.errorbar(xpos, means, yerr=stds, marker="^", color="#2E7D32", capsize=4,
            linewidth=1.8, markersize=6, label="RoBERTa-base 句对微调")
for x, m, s in zip(xpos, means, stds):
    ax.annotate(f"{m:.3f}", (x, m + s + 0.012), ha="center", fontsize=8.5, color="#2E7D32")
ax.set_xlabel("训练数据比例")
ax.set_ylabel("Macro-F1（验证集，800 条）")
ax.set_title("QNLI 数据效率扩展（5 个随机种子，误差棒为标准差）", fontsize=11)
ax.set_xticks(xpos); ax.set_xticklabels([f"{f}%\n(n={eff[f'{f}%']['n_train']})" for f in fracs])
ax.set_ylim(0.48, 0.92)
ax.grid(alpha=0.25, linestyle="--")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=8.4, loc="center left", bbox_to_anchor=(0.02, 0.46))
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig7_data_efficiency.png"), bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.6, 3.8))
names = ["多数类", "直接迁移\n（源域词表）", "适配训练\n（目标域词表）", "E5-small\n+ LR",
         "RoBERTa\n句对微调"]
keys = ["majority", "direct_transfer", "adapted_train", "e5_transfer"]
f1s = [tm[k]["macro_f1"] for k in keys] + [res_full["macro_f1"]]
accs = [tm[k]["accuracy"] for k in keys] + [res_full["accuracy"]]
x = np.arange(len(names)); width = 0.36
b1 = ax.bar(x - width / 2, accs, width, label="Accuracy", color="#B9C4CF")
b2 = ax.bar(x + width / 2, f1s, width, label="Macro-F1", color="#8E1440")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.3f}",
                ha="center", fontsize=7.8)
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8.0)
ax.set_ylim(0, 0.95); ax.set_ylabel("指标值")
ax.set_title("QNLI 迁移设置对比（验证集 800 条）", fontsize=11)
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig8_transfer_compare.png"), bbox_inches="tight")
plt.close(fig)
print("replotted")

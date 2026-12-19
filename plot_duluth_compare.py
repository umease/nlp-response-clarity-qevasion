# -*- coding: utf-8 -*-
"""读取已有指标，绘制 DeBERTa（Duluth 方案）与其余模型的对比图 fig17 / fig18。

输入：outputs/metrics.json、finetune_metrics.json、ensemble_metrics.json、duluth_metrics.json
输出：figures/fig17_model_compare_all.png、figures/fig18_deberta_class_f1.png
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import OUT_DIR, FIG_DIR

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["figure.dpi"] = 150

m = json.load(open(os.path.join(OUT_DIR, "metrics.json"), encoding="utf-8"))
fm = json.load(open(os.path.join(OUT_DIR, "finetune_metrics.json"), encoding="utf-8"))
em = json.load(open(os.path.join(OUT_DIR, "ensemble_metrics.json"), encoding="utf-8"))
dm = json.load(open(os.path.join(OUT_DIR, "duluth_metrics.json"), encoding="utf-8"))

BURG = "#8E1440"
GOLD = "#C9A227"
BLUE = "#3A6EA5"
GRAY = "#B9C4CF"

# ---------- fig17：测试集 Macro-F1 与 Accuracy 对比 ----------
names = ["TF-IDF", "冻结 E5", "RoBERTa", "DeBERTa\n(Duluth)", "三视图融合"]
rows = [m["tfidf_bigram_balanced"], m["e5"], fm["test"], dm["test"], em["test"]["fusion"]]
f1 = [r["macro_f1"] for r in rows]
acc = [r["accuracy"] for r in rows]
ci = [r.get("macro_f1_ci95", [r["macro_f1"], r["macro_f1"]]) for r in rows]
err_lo = [max(0.0, f - c[0]) for f, c in zip(f1, ci)]
err_hi = [max(0.0, c[1] - f) for f, c in zip(f1, ci)]
colors = [GRAY, "#7F9DBF", GOLD, BURG, "#5B2A3E"]

fig, ax = plt.subplots(figsize=(6.6, 3.9))
x = np.arange(len(names))
bars = ax.bar(x, f1, width=0.56, color=colors, yerr=[err_lo, err_hi], capsize=3.5,
              error_kw=dict(ecolor="#555555", lw=1.0))
for i, (v, a) in enumerate(zip(f1, acc)):
    ax.text(i, v + err_hi[i] + 0.018, f"{v:.4f}", ha="center", fontsize=8.6, fontweight="bold")
    ax.text(i, 0.31, f"Acc {a:.3f}", ha="center", fontsize=7.8, color="white")
ax.axhline(m["majority"]["macro_f1"], color="#999999", linestyle=":", linewidth=1.0)
ax.text(-0.42, m["majority"]["macro_f1"] + 0.012, f"多数类 {m['majority']['macro_f1']:.4f}",
        ha="left", fontsize=7.6, color="#666666")
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9)
ax.set_ylim(0.25, 0.78); ax.set_ylabel("测试集 Macro-F1")
ax.set_title("QEvasion 测试集（308 条）：DeBERTa（Duluth 方案）与已有模型对比", fontsize=10.2)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.25, linestyle="--")
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig17_model_compare_all.png"), bbox_inches="tight")
plt.close(fig)

# ---------- fig18：类别级 F1 对比 ----------
labels = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
src = [("RoBERTa", fm["test"], GOLD), ("DeBERTa (Duluth)", dm["test"], BURG),
       ("三视图融合", em["test"]["fusion"], BLUE)]
x = np.arange(3)
w = 0.26
fig, ax = plt.subplots(figsize=(6.4, 3.7))
for k, (nm, r, c) in enumerate(src):
    vals = [r["per_class"][lab]["f1"] for lab in labels]
    bars = ax.bar(x + (k - 1) * w, vals, w, label=nm, color=c)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=7.6)
ax.set_xticks(x); ax.set_xticklabels(["Clear Reply", "Ambivalent", "Clear Non-Reply"], fontsize=9)
ax.set_ylim(0, 1.0); ax.set_ylabel("F1")
ax.set_title("类别级 F1：DeBERTa 的改进集中在哪一类", fontsize=10.2)
ax.legend(frameon=False, fontsize=8.2, loc="upper left", ncol=3)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.25, linestyle="--")
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig18_deberta_class_f1.png"), bbox_inches="tight")
plt.close(fig)

print("saved fig17 / fig18")

# -*- coding: utf-8 -*-
"""跨场景迁移（QNLI）与数据效率扩展（10% / 30% / 100%，5 个随机种子）。

运行：python run_transfer.py
输出：outputs/transfer_metrics.json、predictions_transfer_*.csv、figures/fig7~fig8
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (SEED, LABELS, OUT_DIR, FIG_DIR, Tee, log, set_seed, evaluate,
                    save_predictions, save_json, pair_text, load_adapter_config)

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["figure.dpi"] = 150

sys.stdout = Tee(os.path.join(OUT_DIR, "transfer_log.txt"))
set_seed(SEED)

from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# 字段映射与标签映射来自 configs/qnli_adapter.json（0=entailment、1=not_entailment）
ADAPTER = load_adapter_config("qnli_adapter.json")
LABELS_BIN = ADAPTER["label_names"]


def to_ids(rows, indices):
    """按适配器配置把原始标签映射为 0/1。"""
    lmap = ADAPTER["label_mapping"]
    col = ADAPTER["label_column"]
    return np.array([LABELS_BIN.index(lmap[str(rows[i][col])]) for i in indices])


log("== 步骤1：读取 QNLI（nyu-mll/glue） ==")
qnli = load_dataset(ADAPTER["dataset_name"], ADAPTER.get("config_name", "qnli"))
raw_train = qnli[ADAPTER["splits"]["train"]]
raw_val = qnli[ADAPTER["splits"]["eval"]]
log(f"官方划分 train={len(raw_train)} validation={len(raw_val)}（test 无公开标签）")

N_TRAIN = ADAPTER["sampling"]["n_train"]
N_VAL = ADAPTER["sampling"]["n_eval"]
tr_idx = np.random.RandomState(ADAPTER["sampling"]["train_seed"]).choice(len(raw_train), N_TRAIN, replace=False)
va_idx = np.random.RandomState(ADAPTER["sampling"]["eval_seed"]).choice(len(raw_val), N_VAL, replace=False)

tr_q = [raw_train[i][ADAPTER["text_a_column"]] for i in tr_idx]
tr_s = [raw_train[i][ADAPTER["text_b_column"]] for i in tr_idx]
tr_y = to_ids(raw_train, tr_idx)
va_q = [raw_val[i][ADAPTER["text_a_column"]] for i in va_idx]
va_s = [raw_val[i][ADAPTER["text_b_column"]] for i in va_idx]
va_y = to_ids(raw_val, va_idx)
log(f"抽样后 train={len(tr_y)} 分布={np.bincount(tr_y).tolist()}，val={len(va_y)} 分布={np.bincount(va_y).tolist()}")

tr_pairs = set(zip(tr_q, tr_s))
dup_cross = sum(1 for pair in zip(va_q, va_s) if pair in tr_pairs)
log(f"验证集与训练集完全相同的文本对: {dup_cross}/{len(va_y)}")

tr_texts = pair_text(tr_q, tr_s)
va_texts = pair_text(va_q, va_s)

# 统一为三列标签空间的二分类指标：用 sklearn 二分类直接算 Macro-F1
results = {"sampling": {"n_train": N_TRAIN, "n_val": N_VAL,
                        "train_label_counts": np.bincount(tr_y).tolist(),
                        "val_label_counts": np.bincount(va_y).tolist(),
                        "duplicate_pairs": int(dup_cross)}}


def eval_binary(y_true, y_pred):
    res = evaluate(y_true, y_pred, labels=[0, 1], n_boot=1000)
    pc = res["per_class"]
    res["per_class"] = {LABELS_BIN[0]: pc["Clear Reply"], LABELS_BIN[1]: pc["Ambivalent"]}
    return res


def run_lr(X_tr, y_tr, X_va):
    set_seed(SEED)
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=SEED)
    clf.fit(X_tr, y_tr)
    return clf.predict(X_va), clf.predict_proba(X_va)


# ---------- 多数类基线 ----------
maj = int(np.argmax(np.bincount(tr_y)))
pred_maj = np.full_like(va_y, maj)
proba_maj = np.zeros((len(va_y), 2)); proba_maj[:, maj] = 1.0
res = eval_binary(va_y, pred_maj)
results["majority"] = {"name": "QNLI 多数类基线", **res}
log(f"[多数类基线] Acc={res['accuracy']:.4f} Macro-F1={res['macro_f1']:.4f}")

# ---------- 源域词表 ----------
log("== 步骤2：QEvasion 源域词表 ==")
qe = load_dataset("ailsntua/QEvasion")
qe_texts = pair_text([str(x) for x in qe["train"]["question"]],
                     [str(x) for x in qe["train"]["interview_answer"]])
set_seed(SEED)
vec_src = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
vec_src.fit(qe_texts)
log(f"源域词表大小: {len(vec_src.vocabulary_)}")

# 3.1 直接迁移：源域词表 + 目标域重训分类头
X_tr_d = vec_src.transform(tr_texts); X_va_d = vec_src.transform(va_texts)
pred_d, proba_d = run_lr(X_tr_d, tr_y, X_va_d)
res = eval_binary(va_y, pred_d)
results["direct_transfer"] = {"name": "直接迁移（源域词表+重训分类头）", **res}
log(f"[直接迁移] Acc={res['accuracy']:.4f} Macro-F1={res['macro_f1']:.4f}")
save_predictions(os.path.join(OUT_DIR, "predictions_transfer_direct.csv"), list(range(len(va_y))),
                 va_y, pred_d, proba_d, labels=LABELS_BIN)

# 3.2 适配后训练：目标域重拟合词表
set_seed(SEED)
vec_tgt = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
X_tr_a = vec_tgt.fit_transform(tr_texts); X_va_a = vec_tgt.transform(va_texts)
pred_a, proba_a = run_lr(X_tr_a, tr_y, X_va_a)
res = eval_binary(va_y, pred_a)
results["adapted_train"] = {"name": "适配后训练（目标域重拟合词表）", **res}
log(f"[适配后训练] Acc={res['accuracy']:.4f} Macro-F1={res['macro_f1']:.4f} 目标域词表大小={len(vec_tgt.vocabulary_)}")
save_predictions(os.path.join(OUT_DIR, "predictions_transfer_adapted.csv"), list(range(len(va_y))),
                 va_y, pred_a, proba_a, labels=LABELS_BIN)

# 3.3 冻结 E5-small + LR（与主实验统一 query/passage 前缀）
log("== 步骤3：冻结 E5-small 编码 QNLI ==")
from sentence_transformers import SentenceTransformer
st = SentenceTransformer("intfloat/e5-small-v2")
st.max_seq_length = 512


def e5_encode(qs, ss):
    texts = ["query: " + q + " passage: " + s for q, s in zip(qs, ss)]
    return st.encode(texts, normalize_embeddings=True, show_progress_bar=False,
                     batch_size=64, convert_to_numpy=True)


E_tr = e5_encode(tr_q, tr_s)
E_va = e5_encode(va_q, va_s)
pred_e5, proba_e5 = run_lr(E_tr, tr_y, E_va)
res = eval_binary(va_y, pred_e5)
results["e5_transfer"] = {"name": "冻结 E5-small + LR", **res}
log(f"[冻结 E5-small + LR] Acc={res['accuracy']:.4f} Macro-F1={res['macro_f1']:.4f}")
save_predictions(os.path.join(OUT_DIR, "predictions_transfer_e5.csv"), list(range(len(va_y))),
                 va_y, pred_e5, proba_e5, labels=LABELS_BIN)

# ---------- 数据效率扩展 ----------
log("== 步骤4：数据效率扩展（10% / 30% / 100%，5 个种子） ==")
FRACTIONS = [0.1, 0.3, 1.0]
SEEDS = [42, 43, 44, 45, 46]
eff = {}
for frac in FRACTIONS:
    key = f"{int(frac * 100)}%"
    tf_acc, tf_f1, e5_acc, e5_f1 = [], [], [], []
    n_sub = int(len(tr_texts) * frac)
    for seed in SEEDS:
        perm = np.random.RandomState(seed).permutation(len(tr_texts))
        idx = perm[:n_sub]
        # TF-IDF：每个子集重新拟合词表，避免使用未标注的其余样本
        vec_sub = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
        X_sub = vec_sub.fit_transform([tr_texts[i] for i in idx])
        X_val_sub = vec_sub.transform(va_texts)
        pred, _ = run_lr(X_sub, tr_y[idx], X_val_sub)
        r = eval_binary(va_y, pred)
        tf_acc.append(r["accuracy"]); tf_f1.append(r["macro_f1"])
        # E5：复用预计算向量，只重训分类头
        pred_e, _ = run_lr(E_tr[idx], tr_y[idx], E_va)
        r = eval_binary(va_y, pred_e)
        e5_acc.append(r["accuracy"]); e5_f1.append(r["macro_f1"])
    eff[key] = {
        "n_train": n_sub, "n_seeds": len(SEEDS),
        "tfidf": {"accuracy_mean": float(np.mean(tf_acc)), "accuracy_std": float(np.std(tf_acc, ddof=1)),
                  "macro_f1_mean": float(np.mean(tf_f1)), "macro_f1_std": float(np.std(tf_f1, ddof=1)),
                  "macro_f1_runs": [round(x, 4) for x in tf_f1]},
        "e5": {"accuracy_mean": float(np.mean(e5_acc)), "accuracy_std": float(np.std(e5_acc, ddof=1)),
               "macro_f1_mean": float(np.mean(e5_f1)), "macro_f1_std": float(np.std(e5_f1, ddof=1)),
               "macro_f1_runs": [round(x, 4) for x in e5_f1]},
    }
    log(f"[{key}] n={n_sub} TF-IDF Macro-F1={np.mean(tf_f1):.4f}±{np.std(tf_f1, ddof=1):.4f} | "
        f"E5 Macro-F1={np.mean(e5_f1):.4f}±{np.std(e5_f1, ddof=1):.4f}")
results["data_efficiency"] = eff

# ---------- 图7 数据效率 ----------
fig, ax = plt.subplots(figsize=(6.6, 4.0))
fracs = [10, 30, 100]
xpos = np.arange(len(fracs))
for model, color, marker, label, off in (("tfidf", "#8E1440", "o", "TF-IDF + LR", -16),
                                         ("e5", "#3A6EA5", "s", "冻结 E5-small + LR", 10)):
    means = [eff[f"{f}%"][model]["macro_f1_mean"] for f in fracs]
    stds = [eff[f"{f}%"][model]["macro_f1_std"] for f in fracs]
    ax.errorbar(xpos, means, yerr=stds, marker=marker, color=color, capsize=4,
                linewidth=1.8, markersize=6, label=label)
ax.set_xlabel("训练数据比例")
ax.set_ylabel("Macro-F1（验证集，800 条）")
ax.set_title("QNLI 数据效率扩展（5 个随机种子，误差棒为标准差）", fontsize=11)
ax.set_xticks(xpos); ax.set_xticklabels([f"{f}%\n(n={eff[f'{f}%']['n_train']})" for f in fracs])
ax.set_ylim(0.50, 0.68)
ax.grid(alpha=0.25, linestyle="--")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=9, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig7_data_efficiency.png"), bbox_inches="tight")
plt.close(fig)

# ---------- 图8 迁移对比 ----------
fig, ax = plt.subplots(figsize=(6.8, 3.6))
names = ["多数类基线", "直接迁移\n(源域词表)", "适配后训练\n(目标域词表)", "冻结 E5-small\n+ LR"]
keys = ["majority", "direct_transfer", "adapted_train", "e5_transfer"]
f1s = [results[k]["macro_f1"] for k in keys]
accs = [results[k]["accuracy"] for k in keys]
x = np.arange(len(names)); width = 0.36
b1 = ax.bar(x - width / 2, accs, width, label="Accuracy", color="#B9C4CF")
b2 = ax.bar(x + width / 2, f1s, width, label="Macro-F1", color="#8E1440")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.3f}",
                ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9)
ax.set_ylim(0, 0.82); ax.set_ylabel("指标值")
ax.set_title("QNLI 迁移设置对比（验证集 800 条）", fontsize=11)
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig8_transfer_compare.png"), bbox_inches="tight")
plt.close(fig)

save_json(os.path.join(OUT_DIR, "transfer_metrics.json"), results)
log("== 迁移与数据效率扩展完成 ==")

# -*- coding: utf-8 -*-
"""主实验：QEvasion 上的探索性分析、多数类基线、TF-IDF+LR 与冻结 E5-small+LR。

运行：python run_experiment.py
输出：outputs/metrics.json、outputs/predictions_*.csv、figures/fig1~fig6
"""
import os
import sys
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (SEED, LABELS, ID2LABEL, OUT_DIR, FIG_DIR, Tee, log, set_seed,
                    load_qevasion, pair_text, evaluate, save_predictions, save_json,
                    bootstrap_macro_f1)

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["figure.dpi"] = 150

sys.stdout = Tee(os.path.join(OUT_DIR, "run_log.txt"))
set_seed(SEED)

log("== 步骤1：读取 QEvasion 并检查字段 ==")
data = load_qevasion()
train, test = data["train"], data["test"]
log(f"train={train['n']} test={test['n']}")
log(f"clarity_label 取值: {sorted(set(train['label']))}")
log(f"evasion_label 取值: {sorted(set(train['evasion']))}")

# ---------- 数据质量检查 ----------
def missing_count(values):
    return sum(1 for v in values if v in ("None", "", "nan", "NaN", "null"))

for split_name, part in (("train", train), ("test", test)):
    log(f"[{split_name}] 缺失 question={missing_count(part['question'])} "
        f"answer={missing_count(part['answer'])} label={missing_count(part['label'])} "
        f"url={missing_count(part['url'])} president={missing_count(part['president'])}")

dup_train = sum(c - 1 for c in Counter(zip(train["question"], train["answer"])).values() if c > 1)
dup_test = sum(c - 1 for c in Counter(zip(test["question"], test["answer"])).values() if c > 1)
log(f"完全重复的问答对: train={dup_train} test={dup_test}")

# ---------- 长度统计 ----------
q_tr = np.array([len(q.split()) for q in train["question"]])
a_tr = np.array([len(a.split()) for a in train["answer"]])
q_te = np.array([len(q.split()) for q in test["question"]])
a_te = np.array([len(a.split()) for a in test["answer"]])
log(f"train 问题平均长度 {q_tr.mean():.2f} 词，回答平均长度 {a_tr.mean():.2f} 词，回答中位数 {np.median(a_tr):.0f}，最大 {a_tr.max()}")
log(f"test  问题平均长度 {q_te.mean():.2f} 词，回答平均长度 {a_te.mean():.2f} 词，回答中位数 {np.median(a_te):.0f}，最大 {a_te.max()}")

tr_cnt = Counter(train["y"])
te_cnt = Counter(test["y"])
log("训练集分布: " + ", ".join(f"{ID2LABEL[i]}={tr_cnt[i]}({tr_cnt[i]/train['n']:.1%})" for i in range(3)))
log("测试集分布: " + ", ".join(f"{ID2LABEL[i]}={te_cnt[i]}({te_cnt[i]/test['n']:.1%})" for i in range(3)))

# ---------- 来源与泄漏 ----------
url_overlap = sum(1 for u in test["url"] if u in set(train["url"]))
title_overlap = sum(1 for u in test["title"] if u in set(train["title"]))
q_overlap = sum(1 for q in test["question"] if q in set(train["question"]))
log(f"测试集 url 出现在训练集: {url_overlap}/{test['n']} = {url_overlap/test['n']:.2%}")
log(f"测试集 title 出现在训练集: {title_overlap}/{test['n']} = {title_overlap/test['n']:.2%}")
log(f"测试集 question 文本出现在训练集: {q_overlap}/{test['n']} = {q_overlap/test['n']:.2%}")
log(f"train 独立采访数(url)={len(set(train['url']))}，test 独立采访数={len(set(test['url']))}")
pres = Counter(train["president"])
log("训练集 president 分布: " + ", ".join(f"{k}={v}" for k, v in pres.most_common()))
log(f"测试集 president 缺失: {missing_count(test['president'])}/{test['n']}")

# ---------- 图1 标签分布 ----------
fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.6))
colors = ["#3A6EA5", "#C9A227", "#8E1440"]
for axis, cnt, title, n in ((ax[0], tr_cnt, "训练集", train["n"]), (ax[1], te_cnt, "测试集", test["n"])):
    vals = [cnt[i] for i in range(3)]
    bars = axis.bar(LABELS, vals, color=colors, width=0.62)
    axis.set_title(f"{title}（n={n}）", fontsize=11)
    axis.set_ylabel("样本数")
    axis.set_ylim(0, max(vals) * 1.22)
    axis.tick_params(axis="x", labelsize=9)
    for b, v in zip(bars, vals):
        axis.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02,
                  f"{v}\n({v/n:.1%})", ha="center", va="bottom", fontsize=9)
    axis.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig1_label_distribution.png"), bbox_inches="tight")
plt.close(fig)

# ---------- 图2 长度分布 ----------
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.8))
ax[0].hist(a_tr, bins=60, color="#3A6EA5", alpha=0.85)
ax[0].axvline(np.mean(a_tr), color="#8E1440", linestyle="--", linewidth=1.2)
ax[0].text(np.mean(a_tr) + 30, ax[0].get_ylim()[1] * 0.86, f"均值 {np.mean(a_tr):.0f}", color="#8E1440", fontsize=9)
ax[0].set_title("训练集回答长度分布", fontsize=11)
ax[0].set_xlabel("词数")
ax[0].set_ylabel("样本数")
ax[0].spines[["top", "right"]].set_visible(False)
box_data = [a_tr[train["y"] == c] for c in range(3)]
bp = ax[1].boxplot(box_data, tick_labels=["Clear Reply", "Ambivalent", "Clear Non-Reply"],
                   patch_artist=True, widths=0.5, showfliers=False)
for patch, color in zip(bp["boxes"], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)
for median in bp["medians"]:
    median.set_color("black")
ax[1].set_title("回答长度按清晰度标签对比", fontsize=11)
ax[1].set_ylabel("词数")
ax[1].tick_params(axis="x", labelsize=8.5)
ax[1].spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig2_length_distribution.png"), bbox_inches="tight")
plt.close(fig)

# ---------- 图3 细粒度回避策略分布 ----------
ev_cnt = Counter(train["evasion"])
items = ev_cnt.most_common()
fig, ax = plt.subplots(figsize=(8.6, 3.6))
vals = [v for _, v in items]
bars = ax.bar([k for k, _ in items], vals, color="#3A6EA5", width=0.66)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.015, str(v), ha="center", fontsize=8.5)
ax.set_title("训练集细粒度回避策略分布（evasion_label）", fontsize=11)
ax.set_ylabel("样本数")
ax.tick_params(axis="x", rotation=30, labelsize=8.5)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig3_evasion_distribution.png"), bbox_inches="tight")
plt.close(fig)

# ---------- 图4 来源分布与泄漏 ----------
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
names = [k for k, _ in pres.most_common()]
vals = [pres[k] for k in names]
bars = ax[0].bar([n.replace("Donald J. ", "").replace("George W. ", "").replace("Joseph R. ", "") for n in names],
                 vals, color="#8E1440", width=0.6)
for b, v in zip(bars, vals):
    ax[0].text(b.get_x() + b.get_width() / 2, v + 25, str(v), ha="center", fontsize=9)
ax[0].set_title("训练集样本按总统分布", fontsize=11)
ax[0].set_ylabel("样本数")
ax[0].set_ylim(0, max(vals) * 1.15)
ax[0].spines[["top", "right"]].set_visible(False)
bars = ax[1].bar(["同源采访重叠", "不同采访"], [url_overlap, test["n"] - url_overlap],
                 color=["#C9A227", "#B9C4CF"], width=0.55)
for b, v in zip(bars, [url_overlap, test["n"] - url_overlap]):
    ax[1].text(b.get_x() + b.get_width() / 2, v + 3, f"{v}\n({v/test['n']:.1%})", ha="center", fontsize=9)
ax[1].set_title("测试集与训练集同源采访重叠", fontsize=11)
ax[1].set_ylabel("样本数")
ax[1].set_ylim(0, test["n"] * 0.8)
ax[1].spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig4_source_leakage.png"), bbox_inches="tight")
plt.close(fig)

# ================= 步骤2：基线模型 =================
log("== 步骤2：基线模型 ==")
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

tr_texts = pair_text(train["question"], train["answer"])
te_texts = pair_text(test["question"], test["answer"])
y_tr, y_te = train["y"], test["y"]
results = {}


def run_tfidf(ngram, use_cw, key, name):
    set_seed(SEED)
    vec = TfidfVectorizer(ngram_range=ngram, min_df=2, max_features=50000, sublinear_tf=True)
    X_tr = vec.fit_transform(tr_texts)
    X_te = vec.transform(te_texts)
    clf = LogisticRegression(C=1.0, class_weight="balanced" if use_cw else None,
                             max_iter=2000, random_state=SEED)
    clf.fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    proba = clf.predict_proba(X_te)
    res = evaluate(y_te, pred)
    res["name"] = name
    results[key] = res
    log(f"[{name}] Acc={res['accuracy']:.4f} Macro-F1={res['macro_f1']:.4f} "
        f"CI95=[{res['macro_f1_ci95'][0]:.4f},{res['macro_f1_ci95'][1]:.4f}]")
    return res, clf, vec, pred, proba


# 多数类基线
maj = int(np.argmax(np.bincount(y_tr)))
pred_maj = np.full_like(y_te, maj)
proba_maj = np.zeros((len(y_te), 3))
proba_maj[:, maj] = 1.0
res = evaluate(y_te, pred_maj)
res["name"] = "多数类基线"
results["majority"] = res
log(f"[多数类基线] Acc={res['accuracy']:.4f} Macro-F1={res['macro_f1']:.4f}")

r1, _, _, _, _ = run_tfidf((1, 1), False, "tfidf_uni_nocw", "TF-IDF(unigram)无类别权重")
r2, _, _, _, _ = run_tfidf((1, 1), True, "tfidf_uni_balanced", "TF-IDF(unigram)balanced")
r3, clf_tfidf, vec_tfidf, pred_tfidf, proba_tfidf = run_tfidf(
    (1, 2), True, "tfidf_bigram_balanced", "TF-IDF(unigram+bigram)balanced")
save_predictions(os.path.join(OUT_DIR, "predictions_tfidf.csv"), list(range(len(y_te))),
                 y_te, pred_tfidf, proba_tfidf, test["question"], test["answer"])

# ---------- E5-small ----------
log("加载 E5-small 并编码（query/passage 前缀，max_seq_length=512）...")
from sentence_transformers import SentenceTransformer
st = SentenceTransformer("intfloat/e5-small-v2")
st.max_seq_length = 512


def e5_encode(questions, answers):
    texts = ["query: " + q + " passage: " + a for q, a in zip(questions, answers)]
    return st.encode(texts, normalize_embeddings=True, show_progress_bar=False,
                     batch_size=64, convert_to_numpy=True)


E_tr = e5_encode(train["question"], train["answer"])
E_te = e5_encode(test["question"], test["answer"])
set_seed(SEED)
clf_e5 = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=SEED)
clf_e5.fit(E_tr, y_tr)
pred_e5 = clf_e5.predict(E_te)
proba_e5 = clf_e5.predict_proba(E_te)
res = evaluate(y_te, pred_e5)
res["name"] = "冻结 E5-small + LR"
results["e5"] = res
log(f"[冻结 E5-small + LR] Acc={res['accuracy']:.4f} Macro-F1={res['macro_f1']:.4f} "
    f"CI95=[{res['macro_f1_ci95'][0]:.4f},{res['macro_f1_ci95'][1]:.4f}]")
save_predictions(os.path.join(OUT_DIR, "predictions_e5.csv"), list(range(len(y_te))),
                 y_te, pred_e5, proba_e5, test["question"], test["answer"])

# ---------- 混淆矩阵 ----------
def plot_cm(cm, title, path):
    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    im = ax.imshow(np.array(cm), cmap="Blues")
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels(["CR", "AMB", "CNR"]); ax.set_yticklabels(["CR", "AMB", "CNR"])
    ax.set_xlabel("预测标签"); ax.set_ylabel("真实标签")
    ax.set_title(title, fontsize=11)
    cm_arr = np.array(cm)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm_arr[i, j]), ha="center", va="center",
                    color="white" if cm_arr[i, j] > cm_arr.max() / 2 else "black", fontsize=11)
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


plot_cm(results["tfidf_bigram_balanced"]["confusion_matrix"],
        "TF-IDF + LR 混淆矩阵（Macro-F1=%.4f）" % results["tfidf_bigram_balanced"]["macro_f1"],
        os.path.join(FIG_DIR, "fig5_tfidf_confusion.png"))
plot_cm(results["e5"]["confusion_matrix"],
        "冻结 E5-small + LR 混淆矩阵（Macro-F1=%.4f）" % results["e5"]["macro_f1"],
        os.path.join(FIG_DIR, "fig6_e5_confusion.png"))

# ---------- 泄漏分组分析 ----------
log("== 步骤3：同源采访分组分析 ==")
train_urls = set(train["url"])
overlap_mask = np.array([u in train_urls for u in test["url"]])
group_stats = {}
for key, pred in (("tfidf", pred_tfidf), ("e5", pred_e5)):
    for gname, mask in (("overlap", overlap_mask), ("disjoint", ~overlap_mask)):
        res_g = evaluate(y_te[mask], pred[mask], n_boot=500)
        group_stats[f"{key}_{gname}"] = {
            "n": int(mask.sum()), "accuracy": res_g["accuracy"],
            "macro_f1": res_g["macro_f1"], "macro_f1_ci95": res_g["macro_f1_ci95"]}
        log(f"[{key}/{gname}] n={mask.sum()} Acc={res_g['accuracy']:.4f} Macro-F1={res_g['macro_f1']:.4f}")
results["leakage_groups"] = group_stats

# ---------- 误判样本（供报告案例分析） ----------
errs = []
for i in range(len(y_te)):
    if pred_tfidf[i] != y_te[i]:
        errs.append({
            "id": i, "gold": ID2LABEL[int(y_te[i])], "pred": ID2LABEL[int(pred_tfidf[i])],
            "question": test["question"][i][:160], "answer": test["answer"][i][:260],
            "e5_gold": ID2LABEL[int(y_te[i])], "e5_pred": ID2LABEL[int(pred_e5[i])],
        })
save_json(os.path.join(OUT_DIR, "misclassified_tfidf.json"), errs[:40])
log(f"TF-IDF 误判样本总数: {len(errs)}；已保存前 40 条到 outputs/misclassified_tfidf.json")

save_json(os.path.join(OUT_DIR, "metrics.json"), results)
log("== 主实验完成 ==")

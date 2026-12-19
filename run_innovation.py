# -*- coding: utf-8 -*-
"""附加探索：置信度门控的非对称级联及其概率融合改进（轻量模型版）。

协议（避免测试集调参）：
  1. 在 QEvasion 训练集上做 5 折分组交叉验证（按采访 URL 分组、按标签分层），
     得到每个样本的袋外（out-of-fold）预测与概率；
  2. 用袋外结果选择「验证规则 × 置信度阈值 τ」以及概率融合权重 w；
  3. 用全部训练集重训基分类器与验证器，在测试集上只评估一次；
  4. 用配对 bootstrap 给出 Macro-F1 差值的 95% 置信区间。

运行：python run_innovation.py
输出：outputs/innovation_metrics.json、predictions_innovation.csv、predictions_fusion.csv、figures/fig9~fig10
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (SEED, LABELS, ID2LABEL, LABEL2ID, OUT_DIR, FIG_DIR, Tee, log, set_seed,
                    load_qevasion, pair_text, evaluate, save_predictions, save_json)

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["figure.dpi"] = 150

sys.stdout = Tee(os.path.join(OUT_DIR, "innovation_log.txt"))
set_seed(SEED)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score

CR, AMB, CNR = LABEL2ID["Clear Reply"], LABEL2ID["Ambivalent"], LABEL2ID["Clear Non-Reply"]

log("== 步骤1：读取 QEvasion 并编码 ==")
data = load_qevasion()
train, test = data["train"], data["test"]
y_tr, y_te = train["y"], test["y"]

from sentence_transformers import SentenceTransformer
st = SentenceTransformer("intfloat/e5-small-v2")
st.max_seq_length = 512


def enc(qs, ans):
    texts = ["query: " + q + " passage: " + a for q, a in zip(qs, ans)]
    return st.encode(texts, normalize_embeddings=True, show_progress_bar=False,
                     batch_size=64, convert_to_numpy=True)


E_tr = enc(train["question"], train["answer"])
E_te = enc(test["question"], test["answer"])
X_tr_text = pair_text(train["question"], train["answer"])
X_te_text = pair_text(test["question"], test["answer"])
log(f"训练集 {len(y_tr)}，测试集 {len(y_te)}")


def fit_base(idx):
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=SEED)
    clf.fit(E_tr[idx], y_tr[idx])
    return clf


def fit_verifier(idx):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
    X = vec.fit_transform([X_tr_text[i] for i in idx])
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=SEED)
    clf.fit(X, y_tr[idx])
    return vec, clf


# ---------- 5 折分组交叉验证，得到袋外预测 ----------
log("== 步骤2：5 折分组交叉验证（按采访 URL 分组） ==")
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
oof_base_pred = np.zeros(len(y_tr), dtype=int)
oof_base_proba = np.zeros((len(y_tr), 3))
oof_ver_pred = np.zeros(len(y_tr), dtype=int)
oof_ver_proba = np.zeros((len(y_tr), 3))
for k, (tr_i, va_i) in enumerate(sgkf.split(np.zeros(len(y_tr)), y_tr, np.array(train["url"]))):
    set_seed(SEED + k)
    b = fit_base(tr_i)
    oof_base_pred[va_i] = b.predict(E_tr[va_i])
    oof_base_proba[va_i] = b.predict_proba(E_tr[va_i])
    vec, v = fit_verifier(tr_i)
    oof_ver_pred[va_i] = v.predict(vec.transform([X_tr_text[i] for i in va_i]))
    oof_ver_proba[va_i] = v.predict_proba(vec.transform([X_tr_text[i] for i in va_i]))
    log(f"fold {k + 1}: train={len(tr_i)} val={len(va_i)}")

oof_base = evaluate(y_tr, oof_base_pred)
oof_ver = evaluate(y_tr, oof_ver_pred)
log(f"[OOF 基分类器] Acc={oof_base['accuracy']:.4f} Macro-F1={oof_base['macro_f1']:.4f}")
log(f"[OOF 验证器]   Acc={oof_ver['accuracy']:.4f} Macro-F1={oof_ver['macro_f1']:.4f}")


# ---------- 规则 ----------
def apply_rule(rule, bp, vp):
    out = bp.copy()
    if rule == "majority_rule":
        out[(bp != vp) & ((bp == AMB) | (vp == AMB))] = AMB
    elif rule == "downgrade_only":
        out[((bp == CR) | (bp == CNR)) & (vp == AMB)] = AMB
    elif rule == "upgrade_only":
        out[(bp == AMB) & (vp == CR)] = CR
    elif rule == "asym_both":
        out[((bp == CR) | (bp == CNR)) & (vp == AMB)] = AMB
        out[(bp == AMB) & (vp == CR)] = CR
    elif rule == "trust_verifier":
        out[bp != vp] = vp[bp != vp]
    return out


def cascade(rule, tau, base_pred, base_proba, ver_pred):
    conf = base_proba.max(axis=1)
    out = base_pred.copy()
    low = conf < tau
    out[low] = apply_rule(rule, base_pred[low], ver_pred[low])
    return out, int(low.sum())


RULES = ["majority_rule", "downgrade_only", "upgrade_only", "asym_both", "trust_verifier"]
TAUS = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

log("== 步骤3：袋外结果选择规则与阈值 ==")
grid = []
for rule in RULES:
    for tau in TAUS:
        pred, n_low = cascade(rule, tau, oof_base_pred, oof_base_proba, oof_ver_pred)
        res = evaluate(y_tr, pred, n_boot=300)
        grid.append({"rule": rule, "tau": tau, "oof_macro_f1": res["macro_f1"],
                     "oof_accuracy": res["accuracy"], "n_verify": n_low,
                     "early_exit_rate": 1 - n_low / len(y_tr)})
best = sorted(grid, key=lambda g: (round(g["oof_macro_f1"], 6), g["oof_accuracy"], g["tau"]),
              reverse=True)[0]
log(f"袋外最优配置: rule={best['rule']} tau={best['tau']} OOF Macro-F1={best['oof_macro_f1']:.4f} "
    f"早退率={best['early_exit_rate']:.1%}")

log("== 步骤4：袋外结果选择融合权重 ==")
WS = [round(x * 0.05, 2) for x in range(21)]
fuse_grid = []
for w in WS:
    pred = (w * oof_base_proba + (1 - w) * oof_ver_proba).argmax(axis=1)
    r = evaluate(y_tr, pred, n_boot=300)
    fuse_grid.append({"w_e5": w, "oof_macro_f1": r["macro_f1"], "oof_accuracy": r["accuracy"]})
best_w = sorted(fuse_grid, key=lambda g: (round(g["oof_macro_f1"], 6), g["oof_accuracy"]), reverse=True)[0]
log(f"袋外最优融合权重 w_E5={best_w['w_e5']} OOF Macro-F1={best_w['oof_macro_f1']:.4f}")

# ---------- 全量重训，测试集只评估一次 ----------
log("== 步骤5：全量重训并在测试集上一次性评估 ==")
set_seed(SEED)
base = fit_base(np.arange(len(y_tr)))
vec_full, verifier = fit_verifier(np.arange(len(y_tr)))
base_te_pred = base.predict(E_te)
base_te_proba = base.predict_proba(E_te)
ver_te_pred = verifier.predict(vec_full.transform(X_te_text))
ver_te_proba = verifier.predict_proba(vec_full.transform(X_te_text))

base_te = evaluate(y_te, base_te_pred)
ver_te = evaluate(y_te, ver_te_pred)
final_pred, n_low_te = cascade(best["rule"], best["tau"], base_te_pred, base_te_proba, ver_te_pred)
casc_te = evaluate(y_te, final_pred)
fuse_proba_te = best_w["w_e5"] * base_te_proba + (1 - best_w["w_e5"]) * ver_te_proba
fuse_pred_te = fuse_proba_te.argmax(axis=1)
fuse_te = evaluate(y_te, fuse_pred_te)

log(f"[test 基分类器] Acc={base_te['accuracy']:.4f} Macro-F1={base_te['macro_f1']:.4f}")
log(f"[test 验证器]   Acc={ver_te['accuracy']:.4f} Macro-F1={ver_te['macro_f1']:.4f}")
log(f"[test 级联 {best['rule']} τ={best['tau']}] Acc={casc_te['accuracy']:.4f} Macro-F1={casc_te['macro_f1']:.4f} "
    f"验证={n_low_te}/{len(y_te)} 早退率={1 - n_low_te / len(y_te):.1%}")
log(f"[test 融合 w={best_w['w_e5']}] Acc={fuse_te['accuracy']:.4f} Macro-F1={fuse_te['macro_f1']:.4f}")

rng = np.random.RandomState(SEED)
n = len(y_te)
delta_c, delta_f = [], []
for _ in range(2000):
    idx = rng.randint(0, n, n)
    f_base = f1_score(y_te[idx], base_te_pred[idx], average="macro")
    delta_c.append(f1_score(y_te[idx], final_pred[idx], average="macro") - f_base)
    delta_f.append(f1_score(y_te[idx], fuse_pred_te[idx], average="macro") - f_base)
c_lo, c_hi = np.percentile(delta_c, [2.5, 97.5])
f_lo, f_hi = np.percentile(delta_f, [2.5, 97.5])
log(f"Macro-F1 差值（级联-基线）= {casc_te['macro_f1'] - base_te['macro_f1']:+.4f}，95% CI [{c_lo:+.4f}, {c_hi:+.4f}]")
log(f"Macro-F1 差值（融合-基线）= {fuse_te['macro_f1'] - base_te['macro_f1']:+.4f}，95% CI [{f_lo:+.4f}, {f_hi:+.4f}]")

rule_compare = {}
for rule in RULES:
    pred, n_low = cascade(rule, best["tau"], base_te_pred, base_te_proba, ver_te_pred)
    res = evaluate(y_te, pred, n_boot=500)
    rule_compare[rule] = {"accuracy": res["accuracy"], "macro_f1": res["macro_f1"], "n_verify": n_low,
                          "per_class_f1": {k: v["f1"] for k, v in res["per_class"].items()}}

# ---------- 图9：袋外选择过程 ----------
fig, axes = plt.subplots(2, 1, figsize=(7.8, 6.4))
ax = axes[0]
style = {"majority_rule": ("#8E1440", "o", "多数票规则（一方为 AMB 即归 AMB）"),
         "downgrade_only": ("#3A6EA5", "s", "仅降级 CR/CNR→AMB"),
         "upgrade_only": ("#C9A227", "^", "仅升级 AMB→CR"),
         "asym_both": ("#2E7D5B", "D", "非对称双向（降级+升级）"),
         "trust_verifier": ("#7A7A7A", "x", "完全信任验证器")}
for rule in RULES:
    vals = [g["oof_macro_f1"] for g in grid if g["rule"] == rule]
    ax.plot(TAUS, vals, marker=style[rule][1], color=style[rule][0], label=style[rule][2],
            linewidth=1.4, markersize=4)
ax.axhline(oof_base["macro_f1"], color="black", linestyle="--", linewidth=1.0, label="基分类器（不验证）")
ax.set_xlabel("置信度阈值 τ（低于 τ 进入验证）")
ax.set_ylabel("袋外 Macro-F1")
ax.set_title("(a) 硬规则级联随阈值的变化", fontsize=11)
ax.grid(alpha=0.25, linestyle="--")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=7.6, frameon=True, framealpha=0.92, edgecolor="none", loc="upper right")

ax = axes[1]
ax.plot([g["w_e5"] for g in fuse_grid], [g["oof_macro_f1"] for g in fuse_grid],
        marker="o", color="#8E1440", linewidth=1.6, markersize=4)
ax.axvline(best_w["w_e5"], color="#3A6EA5", linestyle="--", linewidth=1.1)
ax.text(0.31, 0.5155, f"w={best_w['w_e5']:.2f}, OOF F1={best_w['oof_macro_f1']:.3f}",
        fontsize=8, color="#3A6EA5")
ax.set_xlabel("E5 概率权重 w（TF-IDF 权重 1-w）")
ax.set_ylabel("袋外 Macro-F1")
ax.set_title("(b) 双视图概率融合的权重选择", fontsize=11)
ax.grid(alpha=0.25, linestyle="--")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig9_innovation_dev.png"), bbox_inches="tight")
plt.close(fig)

# ---------- 图10：测试集对比 ----------
fig, ax = plt.subplots(figsize=(7.2, 3.7))
names = ["基分类器\n(E5-small+LR)", "验证器\n(TF-IDF+LR)", "置信度门控\n非对称级联", "双视图\n概率融合"]
f1s = [base_te["macro_f1"], ver_te["macro_f1"], casc_te["macro_f1"], fuse_te["macro_f1"]]
accs = [base_te["accuracy"], ver_te["accuracy"], casc_te["accuracy"], fuse_te["accuracy"]]
x = np.arange(len(names)); wbar = 0.36
b1 = ax.bar(x - wbar / 2, accs, wbar, label="Accuracy", color="#B9C4CF")
b2 = ax.bar(x + wbar / 2, f1s, wbar, label="Macro-F1", color="#8E1440")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.3f}",
                ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8.8)
ax.set_ylim(0, 0.8); ax.set_ylabel("指标值")
ax.set_title("测试集结果（308 条，单次评估）", fontsize=11)
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig10_innovation_test.png"), bbox_inches="tight")
plt.close(fig)

# ---------- 保存 ----------
save_predictions(os.path.join(OUT_DIR, "predictions_innovation.csv"), list(range(n)),
                 y_te, final_pred, base_te_proba, test["question"], test["answer"])
save_predictions(os.path.join(OUT_DIR, "predictions_fusion.csv"), list(range(n)),
                 y_te, fuse_pred_te, fuse_proba_te, test["question"], test["answer"])
results = {
    "protocol": {"cv": "StratifiedGroupKFold(5) by interview url",
                 "selection": "out-of-fold predictions on training set; test evaluated once"},
    "oof": {"base": oof_base, "verifier": oof_ver, "grid": grid, "selected": best,
            "fusion_grid": fuse_grid, "fusion_selected": best_w},
    "test": {
        "base": base_te, "verifier": ver_te, "cascade": casc_te, "fusion": fuse_te,
        "n_verify": n_low_te, "early_exit_rate": 1 - n_low_te / n,
        "delta_macro_f1": float(casc_te["macro_f1"] - base_te["macro_f1"]),
        "delta_ci95": [float(c_lo), float(c_hi)],
        "fusion_delta_macro_f1": float(fuse_te["macro_f1"] - base_te["macro_f1"]),
        "fusion_delta_ci95": [float(f_lo), float(f_hi)],
        "rule_compare": rule_compare,
    },
}
save_json(os.path.join(OUT_DIR, "innovation_metrics.json"), results)
log("== 创新点实验完成 ==")

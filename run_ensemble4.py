# -*- coding: utf-8 -*-
"""四视图概率融合：RoBERTa 句对微调 + DeBERTa 句对微调（Duluth 方案）+ 冻结 E5-small + TF-IDF。

在 run_ensemble.py（三视图）基础上加入 DeBERTa 的 5 折袋外概率，权重在训练集
5 折分组交叉验证（按 url 分组，种子 42，与 run_finetune.py / run_duluth.py 相同折）
的袋外概率上以 0.05 为步长网格搜索，测试集只评估一次。

运行：python run_ensemble4.py
输出：outputs/ensemble4_metrics.json、outputs/predictions_fusion4.csv、
      figures/fig19_fusion4_test.png、outputs/ensemble4_log.txt
"""
import os
import sys
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (SEED, LABELS, OUT_DIR, FIG_DIR, Tee, log, set_seed,
                    load_qevasion, pair_text, evaluate, save_predictions, save_json)

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["figure.dpi"] = 150

sys.stdout = Tee(os.path.join(OUT_DIR, "ensemble4_log.txt"))
set_seed(SEED)

log("== 四视图概率融合（RoBERTa + DeBERTa + E5 + TF-IDF，OOF 选权重，测试集单次评估） ==")
data = load_qevasion()
train, test = data["train"], data["test"]
y_tr, y_te = train["y"], test["y"]
tr_texts = pair_text(train["question"], train["answer"])
te_texts = pair_text(test["question"], test["answer"])

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
folds = list(sgkf.split(np.zeros(len(y_tr)), y_tr, np.array(train["url"])))


def read_probs(name):
    df = pd.read_csv(os.path.join(OUT_DIR, name), encoding="utf-8")
    return df, df.iloc[:, 4:7].to_numpy(dtype=float)


# ---------- RoBERTa / DeBERTa 的 OOF 与测试概率（已有文件） ----------
rob_oof_df, rob_oof = read_probs("predictions_roberta_oof.csv")
rob_te_df, rob_te = read_probs("predictions_roberta.csv")
deb_oof_df, deb_oof = read_probs("predictions_deberta_oof.csv")
deb_te_df, deb_te = read_probs("predictions_deberta.csv")
assert len(rob_oof) == len(y_tr) == len(deb_oof), (len(rob_oof), len(deb_oof))
log(f"RoBERTa OOF: Acc={(rob_oof.argmax(1)==y_tr).mean():.4f} "
    f"Macro-F1={f1_score(y_tr, rob_oof.argmax(1), average='macro'):.4f}")
log(f"DeBERTa OOF: Acc={(deb_oof.argmax(1)==y_tr).mean():.4f} "
    f"Macro-F1={f1_score(y_tr, deb_oof.argmax(1), average='macro'):.4f}")

# ---------- E5 OOF / 测试概率 ----------
log("计算 E5-small 的 5 折袋外概率（编码一次，逐折训练逻辑回归头）...")
from sentence_transformers import SentenceTransformer
st = SentenceTransformer("intfloat/e5-small-v2")
st.max_seq_length = 512


def e5_encode(qs, ans):
    texts = ["query: " + q + " passage: " + a for q, a in zip(qs, ans)]
    return st.encode(texts, normalize_embeddings=True, show_progress_bar=False,
                     batch_size=64, convert_to_numpy=True)


E_tr = e5_encode(train["question"], train["answer"])
e5_oof = np.zeros((len(y_tr), 3))
for fi, (tri, devi) in enumerate(folds):
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=SEED)
    clf.fit(E_tr[tri], y_tr[tri])
    e5_oof[devi] = clf.predict_proba(E_tr[devi])
log(f"E5 OOF: Acc={(e5_oof.argmax(1)==y_tr).mean():.4f} "
    f"Macro-F1={f1_score(y_tr, e5_oof.argmax(1), average='macro'):.4f}")
e5_te_df, e5_te = read_probs("predictions_e5.csv")

# ---------- TF-IDF OOF / 测试概率 ----------
log("计算 TF-IDF（unigram+bigram，balanced）的 5 折袋外概率...")
tf_oof = np.zeros((len(y_tr), 3))
for fi, (tri, devi) in enumerate(folds):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
    X_tr = vec.fit_transform([tr_texts[i] for i in tri])
    X_dev = vec.transform([tr_texts[i] for i in devi])
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=SEED)
    clf.fit(X_tr, y_tr[tri])
    tf_oof[devi] = clf.predict_proba(X_dev)
log(f"TF-IDF OOF: Acc={(tf_oof.argmax(1)==y_tr).mean():.4f} "
    f"Macro-F1={f1_score(y_tr, tf_oof.argmax(1), average='macro'):.4f}")
tf_te_df, tf_te = read_probs("predictions_tfidf.csv")

# ---------- 网格搜索四视图权重（步长 0.05，和为 1） ----------
STEP = 0.05
grid = []
for w_r in np.arange(0, 1 + 1e-9, STEP):
    for w_d in np.arange(0, 1 - w_r + 1e-9, STEP):
        for w_e in np.arange(0, 1 - w_r - w_d + 1e-9, STEP):
            w_t = 1.0 - w_r - w_d - w_e
            if w_t < -1e-9:
                continue
            grid.append((round(float(w_r), 2), round(float(w_d), 2),
                         round(float(w_e), 2), round(float(w_t), 2)))
log(f"权重网格组合数: {len(grid)}（步长 {STEP}，权重和为 1）")

best = None
rows = []
for w_r, w_d, w_e, w_t in grid:
    p = w_r * rob_oof + w_d * deb_oof + w_e * e5_oof + w_t * tf_oof
    f1 = f1_score(y_tr, p.argmax(1), average="macro")
    rows.append((f1, w_r, w_d, w_e, w_t))
    if best is None or f1 > best[0]:
        best = (f1, w_r, w_d, w_e, w_t)
rows.sort(reverse=True)
best_f1, w_r, w_d, w_e, w_t = best
fus_oof = w_r * rob_oof + w_d * deb_oof + w_e * e5_oof + w_t * tf_oof
log(f"OOF 最优权重: RoBERTa={w_r:.2f}, DeBERTa={w_d:.2f}, E5={w_e:.2f}, TF-IDF={w_t:.2f}, OOF Macro-F1={best_f1:.4f}")
log("OOF 前 5 组: " + "; ".join(
    f"({r[1]:.2f},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f})→{r[0]:.4f}" for r in rows[:5]))

# 三视图（原有权重）与四视图的 OOF 对照
em = json.load(open(os.path.join(OUT_DIR, "ensemble_metrics.json"), encoding="utf-8"))
w3 = em["weights"]
fus3_oof = w3["roberta"] * rob_oof + w3["e5"] * e5_oof + w3["tfidf"] * tf_oof
log(f"三视图（原权重 {w3['roberta']:.2f}/{w3['e5']:.2f}/{w3['tfidf']:.2f}）OOF Macro-F1="
    f"{f1_score(y_tr, fus3_oof.argmax(1), average='macro'):.4f}")
log(f"仅 RoBERTa+DeBERTa 等权 OOF Macro-F1="
    f"{f1_score(y_tr, (0.5*rob_oof+0.5*deb_oof).argmax(1), average='macro'):.4f}")

# ---------- 测试集评估 ----------
def eval_probs(probs, y, name):
    pred = probs.argmax(1)
    res = evaluate(y, pred, n_boot=1000)
    res["name"] = name
    return res, pred


fus4_te = w_r * rob_te + w_d * deb_te + w_e * e5_te + w_t * tf_te
res_f4, pred_f4 = eval_probs(fus4_te, y_te, "四视图概率融合（RoBERTa+DeBERTa+E5+TF-IDF）")
fus3_te = w3["roberta"] * rob_te + w3["e5"] * e5_te + w3["tfidf"] * tf_te
res_f3, pred_f3 = eval_probs(fus3_te, y_te, "三视图概率融合")
res_rob, pred_rob = eval_probs(rob_te, y_te, "RoBERTa")
res_deb, pred_deb = eval_probs(deb_te, y_te, "DeBERTa")
res_rd, pred_rd = eval_probs(0.5 * rob_te + 0.5 * deb_te, y_te, "RoBERTa+DeBERTa 等权")

for tag, res in (("RoBERTa", res_rob), ("DeBERTa", res_deb), ("RoBERTa+DeBERTa", res_rd),
                 ("三视图", res_f3), ("四视图", res_f4)):
    log(f"[测试集 {tag}] Acc={res['accuracy']:.4f} Macro-F1={res['macro_f1']:.4f} "
        f"CI95=[{res['macro_f1_ci95'][0]:.4f},{res['macro_f1_ci95'][1]:.4f}]")
    log("  " + ", ".join(f"{k}: F1={v['f1']:.4f}" for k, v in res["per_class"].items()))


def paired_ci(pred_a, pred_b):
    rng = np.random.RandomState(SEED)
    deltas = []
    for _ in range(1000):
        idx = rng.randint(0, len(y_te), len(y_te))
        deltas.append(f1_score(y_te[idx], pred_a[idx], average="macro") -
                      f1_score(y_te[idx], pred_b[idx], average="macro"))
    return float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


ci_vs_rob = paired_ci(pred_f4, pred_rob)
ci_vs_f3 = paired_ci(pred_f4, pred_f3)
log(f"配对 bootstrap（四视图 - RoBERTa）: Δ={res_f4['macro_f1']-res_rob['macro_f1']:+.4f}, "
    f"95% CI=[{ci_vs_rob[0]:+.4f},{ci_vs_rob[1]:+.4f}]")
log(f"配对 bootstrap（四视图 - 三视图）: Δ={res_f4['macro_f1']-res_f3['macro_f1']:+.4f}, "
    f"95% CI=[{ci_vs_f3[0]:+.4f},{ci_vs_f3[1]:+.4f}]")

save_predictions(os.path.join(OUT_DIR, "predictions_fusion4.csv"), list(range(len(y_te))),
                 y_te, pred_f4, fus4_te, test["question"], test["answer"])

save_json(os.path.join(OUT_DIR, "ensemble4_metrics.json"), {
    "weights": {"roberta": w_r, "deberta": w_d, "e5": w_e, "tfidf": w_t, "step": STEP},
    "oof": {
        "roberta": {"accuracy": float((rob_oof.argmax(1) == y_tr).mean()),
                    "macro_f1": float(f1_score(y_tr, rob_oof.argmax(1), average="macro"))},
        "deberta": {"accuracy": float((deb_oof.argmax(1) == y_tr).mean()),
                    "macro_f1": float(f1_score(y_tr, deb_oof.argmax(1), average="macro"))},
        "e5": {"accuracy": float((e5_oof.argmax(1) == y_tr).mean()),
               "macro_f1": float(f1_score(y_tr, e5_oof.argmax(1), average="macro"))},
        "tfidf": {"accuracy": float((tf_oof.argmax(1) == y_tr).mean()),
                  "macro_f1": float(f1_score(y_tr, tf_oof.argmax(1), average="macro"))},
        "fusion4": {"accuracy": float((fus_oof.argmax(1) == y_tr).mean()),
                    "macro_f1": float(best_f1)},
        "fusion3": {"macro_f1": float(f1_score(y_tr, fus3_oof.argmax(1), average="macro"))},
        "rob_deb_equal": {"macro_f1": float(f1_score(y_tr, (0.5 * rob_oof + 0.5 * deb_oof).argmax(1), average="macro"))},
        "top5": [{"w_roberta": r[1], "w_deberta": r[2], "w_e5": r[3], "w_tfidf": r[4],
                  "macro_f1": float(r[0])} for r in rows[:5]],
    },
    "test": {
        "roberta": res_rob, "deberta": res_deb, "rob_deb_equal": res_rd,
        "fusion3": res_f3, "fusion4": res_f4,
        "delta_vs_roberta": float(res_f4["macro_f1"] - res_rob["macro_f1"]),
        "delta_vs_roberta_ci95": list(ci_vs_rob),
        "delta_vs_fusion3": float(res_f4["macro_f1"] - res_f3["macro_f1"]),
        "delta_vs_fusion3_ci95": list(ci_vs_f3),
    },
})

# ---------- 图 19：测试集对比（五模型 + 三/四视图） ----------
names = ["TF-IDF", "E5-small", "DeBERTa\n(Duluth)", "RoBERTa", "RoBERTa+\nDeBERTa", "三视图\n融合", "四视图\n融合"]
accs = [em["test"]["tfidf"]["accuracy"], em["test"]["e5"]["accuracy"], res_deb["accuracy"],
        res_rob["accuracy"], res_rd["accuracy"], res_f3["accuracy"], res_f4["accuracy"]]
f1s = [em["test"]["tfidf"]["macro_f1"], em["test"]["e5"]["macro_f1"], res_deb["macro_f1"],
       res_rob["macro_f1"], res_rd["macro_f1"], res_f3["macro_f1"], res_f4["macro_f1"]]
x = np.arange(len(names)); width = 0.38
fig, ax = plt.subplots(figsize=(7.6, 3.8))
b1 = ax.bar(x - width / 2, accs, width, label="Accuracy", color="#B9C4CF")
b2 = ax.bar(x + width / 2, f1s, width, label="Macro-F1", color="#8E1440")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.3f}",
                ha="center", fontsize=7.6)
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8.2)
ax.set_ylim(0, 0.95); ax.set_ylabel("指标值")
ax.set_title("QEvasion 测试集（308 条）：加入 DeBERTa 的四视图融合", fontsize=10.6)
ax.legend(frameon=False, fontsize=8.4, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig19_fusion4_test.png"), bbox_inches="tight")
plt.close(fig)
log("== 四视图概率融合完成 ==")

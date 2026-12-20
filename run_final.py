# -*- coding: utf-8 -*-
"""最终模型：在旧三视图（RoBERTa 5 折 + E5 + TF-IDF）基础上加入 RoBERTa 10 折与
DeBERTa（Duluth）各 0.05 权重，权重由 OOF 增量网格搜索与稳健性约束确定，测试集单次评估。"""
import os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
from common import SEED, LABELS, OUT_DIR, FIG_DIR, log, load_qevasion, evaluate, save_predictions, save_json

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["figure.dpi"] = 150

data = load_qevasion(); train, test = data["train"], data["test"]
y_tr, y_te = train["y"], test["y"]
z = np.load(os.path.join(OUT_DIR, "explore_probs.npz"))

def rd(p):
    df = pd.read_csv(os.path.join(OUT_DIR, p))
    return df.iloc[:, 4:7].to_numpy(float)

r5o, r5t = z["rob_oof"], z["rob_te"]
r10o, r10t = rd("predictions_roberta10_oof.csv"), rd("predictions_roberta10.csv")
mto, mtt = rd("predictions_multitask_oof.csv"), rd("predictions_multitask.csv")
debo, debt = z["deb_oof"], z["deb_te"]
e5o, e5t = z["e5_oof"], z["e5_te"]
tfo, tft = z["tf_oof"], z["tf_te"]
w = {"roberta": 0.27, "e5": 0.18, "tfidf": 0.45, "roberta10": 0.05, "deberta": 0.05}
fo = (w["roberta"] * r5o + w["e5"] * e5o + w["tfidf"] * tfo +
      w["roberta10"] * r10o + w["deberta"] * debo)
ft = (w["roberta"] * r5t + w["e5"] * e5t + w["tfidf"] * tft +
      w["roberta10"] * r10t + w["deberta"] * debt)
old_o = 0.3 * r5o + 0.2 * e5o + 0.5 * tfo
old_t = 0.3 * r5t + 0.2 * e5t + 0.5 * tft
res_oof = evaluate(y_tr, fo.argmax(1), n_boot=1000)
res_te = evaluate(y_te, ft.argmax(1), n_boot=1000)
log(f"[最终模型 OOF] Acc={res_oof['accuracy']:.4f} Macro-F1={res_oof['macro_f1']:.4f}")
log(f"[最终模型 TEST] Acc={res_te['accuracy']:.4f} Macro-F1={res_te['macro_f1']:.4f} "
    f"CI=[{res_te['macro_f1_ci95'][0]:.4f},{res_te['macro_f1_ci95'][1]:.4f}]")
log("per-class: " + ", ".join(f"{k}: P={v['precision']:.4f} R={v['recall']:.4f} F1={v['f1']:.4f}"
                              for k, v in res_te["per_class"].items()))
log(f"CM: {res_te['confusion_matrix']}")

def paired(pred_a, pred_b):
    rng = np.random.RandomState(SEED)
    d = []
    for _ in range(1000):
        idx = rng.randint(0, len(y_te), len(y_te))
        d.append(f1_score(y_te[idx], pred_a[idx], average="macro") -
                 f1_score(y_te[idx], pred_b[idx], average="macro"))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(lo), float(hi)

old_pred = old_t.argmax(1); new_pred = ft.argmax(1)
ci_old = paired(new_pred, old_pred)
ci_r10 = paired(new_pred, r10t.argmax(1))
log(f"vs 旧三视图 Δ={res_te['macro_f1'] - f1_score(y_te, old_pred, average='macro'):+.4f} CI={ci_old}")
log(f"vs RoBERTa10 Δ={res_te['macro_f1'] - f1_score(y_te, r10t.argmax(1), average='macro'):+.4f} CI={ci_r10}")

# 各单模型与旧融合的指标
single = {
    "TF-IDF + LR": (tft.argmax(1), tft),
    "冻结 E5-small + LR": (e5t.argmax(1), e5t),
    "RoBERTa-base 5 折": (r5t.argmax(1), r5t),
    "RoBERTa-base 10 折": (r10t.argmax(1), r10t),
    "RoBERTa 多任务 5 折": (mtt.argmax(1), mtt),
    "DeBERTa-v3-base（Duluth）": (debt.argmax(1), debt),
    "旧三视图融合": (old_pred, old_t),
    "最终融合": (new_pred, ft),
}
single_res = {}
for name, (pred, prob) in single.items():
    r = evaluate(y_te, pred, n_boot=1000)
    single_res[name] = {"accuracy": r["accuracy"], "macro_f1": r["macro_f1"],
                        "macro_f1_ci95": r["macro_f1_ci95"]}
    log(f"{name}: Acc={r['accuracy']:.4f} F1={r['macro_f1']:.4f}")

save_predictions(os.path.join(OUT_DIR, "predictions_final.csv"), list(range(len(y_te))),
                 y_te, new_pred, ft, test["question"], test["answer"])
save_json(os.path.join(OUT_DIR, "final_metrics.json"), {
    "weights": w, "oof": res_oof, "test": res_te,
    "delta_vs_old_fusion3": float(res_te["macro_f1"] - f1_score(y_te, old_pred, average="macro")),
    "delta_vs_old_ci95": list(ci_old),
    "delta_vs_roberta10": float(res_te["macro_f1"] - f1_score(y_te, r10t.argmax(1), average="macro")),
    "delta_vs_roberta10_ci95": list(ci_r10),
    "single_test": single_res,
    "multitask_test": {"accuracy": float(accuracy_score(y_te, mtt.argmax(1))),
                       "macro_f1": float(f1_score(y_te, mtt.argmax(1), average="macro"))},
})

# 图 23：模型对比（横向条形图，标签更易读）
order = ["TF-IDF + LR", "冻结 E5-small + LR", "DeBERTa-v3-base", "RoBERTa 5 折",
         "RoBERTa 10 折", "RoBERTa 多任务 5 折", "旧三视图融合", "最终融合"]
_key = {"TF-IDF + LR": "TF-IDF + LR", "冻结 E5-small + LR": "冻结 E5-small + LR",
        "DeBERTa-v3-base": "DeBERTa-v3-base（Duluth）", "RoBERTa 5 折": "RoBERTa-base 5 折",
        "RoBERTa 10 折": "RoBERTa-base 10 折", "RoBERTa 多任务 5 折": "RoBERTa 多任务 5 折",
        "旧三视图融合": "旧三视图融合", "最终融合": "最终融合"}
accs = [single_res[_key[n]]["accuracy"] for n in order]
f1s = [single_res[_key[n]]["macro_f1"] for n in order]
y = np.arange(len(order)); height = 0.36
fig, ax = plt.subplots(figsize=(8.8, 4.6))
b1 = ax.barh(y + height/2, accs, height, label="Accuracy", color="#B9C4CF")
b2 = ax.barh(y - height/2, f1s, height, label="Macro-F1", color="#8E1440")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_width() + 0.008, b.get_y() + b.get_height()/2, f"{b.get_width():.3f}",
                va="center", fontsize=8.6)
ax.set_yticks(y); ax.set_yticklabels(order, fontsize=10)
ax.invert_yaxis()
ax.set_xlim(0, 0.95); ax.set_xlabel("指标值", fontsize=10)
ax.set_title("QEvasion 测试集（308 条）：单模型与最终融合", fontsize=11.5)
ax.legend(frameon=False, fontsize=9.5, loc="lower right")
ax.tick_params(axis="x", labelsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig23_final_compare.png"), bbox_inches="tight")
plt.close(fig)

# 图 24：最终混淆矩阵
cm = np.array(res_te["confusion_matrix"])
fig, ax = plt.subplots(figsize=(4.8, 4.0))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(3)); ax.set_yticks(range(3))
ax.set_xticklabels(["CR", "AMB", "CNR"], fontsize=9)
ax.set_yticklabels(["CR", "AMB", "CNR"], fontsize=9)
for i in range(3):
    for j in range(3):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                color="white" if cm[i, j] > cm.max()*0.55 else "black", fontsize=11)
ax.set_xlabel("预测标签"); ax.set_ylabel("真实标签")
ax.set_title("最终融合混淆矩阵（测试集 308 条）", fontsize=10.5)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig24_final_confusion.png"), bbox_inches="tight")
plt.close(fig)
log("saved fig23 / fig24")

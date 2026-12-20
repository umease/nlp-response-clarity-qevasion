# -*- coding: utf-8 -*-
"""改进模型：RoBERTa-base 句对微调（5 折按采访 url 分组交叉验证，测试集取 5 折概率平均）。

方法依据：
  - Thomas et al. (2024) QEvasion 的句对微调设定（[CLS] question [SEP] answer [SEP]）；
  - Turk et al. (2026) CLaC 在 SemEval-2026 Task 6 上的加权交叉熵与编码器微调流程；
  - Kawada (2026) AsymVerify 的误差结构观察（错误集中在 Ambivalent 边界）。

运行：python run_finetune.py
输出：outputs/finetune10_metrics.json、outputs/predictions_roberta10.csv、
      outputs/predictions_roberta10_oof.csv、outputs/finetune10_log.txt
"""
import os
import sys
import gc
import time
import contextlib

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, accuracy_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (SEED, LABELS, ID2LABEL, OUT_DIR, FIG_DIR, Tee, log, set_seed,
                    load_qevasion, evaluate, save_predictions, save_json)

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["figure.dpi"] = 150

sys.stdout = Tee(os.path.join(OUT_DIR, "finetune10_log.txt"))

MODEL_NAME = os.environ.get("ROBERTA_MODEL", "roberta-base")
MAX_LEN = 512
BATCH_SIZE = 8
LR = float(os.environ.get("ROB_LR", "2e-5"))
EPOCHS = int(os.environ.get("ROB_EPOCHS", "6"))
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
N_FOLDS = int(os.environ.get("ROB_FOLDS", "10"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          get_linear_schedule_with_warmup)

log("== RoBERTa-base 句对微调（10 折分组交叉验证） ==")
log(f"device={DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}), "
    f"torch={torch.__version__}, model={MODEL_NAME}")
log(f"max_len={MAX_LEN}, batch_size={BATCH_SIZE}, lr={LR}, epochs={EPOCHS}, "
    f"warmup={WARMUP_RATIO}, weight_decay={WEIGHT_DECAY}, folds={N_FOLDS}")

data = load_qevasion()
train, test = data["train"], data["test"]
y_tr, y_te = train["y"], test["y"]

tok = AutoTokenizer.from_pretrained(MODEL_NAME)


def encode_pairs(questions, answers, indices):
    enc = tok([questions[i] for i in indices], [answers[i] for i in indices],
              truncation="only_second", max_length=MAX_LEN, padding=False,
              return_attention_mask=True)
    ids = [np.asarray(x, dtype=np.int64) for x in enc["input_ids"]]
    mask = [np.asarray(x, dtype=np.int64) for x in enc["attention_mask"]]
    return ids, mask


def make_collate():
    def collate(batch):
        m = max(len(b[0]) for b in batch)
        ids = torch.zeros(len(batch), m, dtype=torch.long)
        mask = torch.zeros(len(batch), m, dtype=torch.long)
        for i, (a, b, _) in enumerate(batch):
            n = len(a)
            ids[i, :n] = torch.from_numpy(a)
            mask[i, :n] = torch.from_numpy(b)
        ys = torch.tensor([b[2] for b in batch], dtype=torch.long)
        return ids, mask, ys
    return collate


def amp_ctx():
    if DEVICE == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def predict_probs(model, loader):
    model.eval()
    outs = []
    with torch.no_grad():
        for ids, mask, _ in loader:
            with amp_ctx():
                logits = model(input_ids=ids.to(DEVICE), attention_mask=mask.to(DEVICE)).logits
            outs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(outs)


# 预先编码训练集与测试集
t0 = time.time()
tr_ids, tr_mask = encode_pairs(train["question"], train["answer"], range(train["n"]))
te_ids, te_mask = encode_pairs(test["question"], test["answer"], range(test["n"]))
log(f"分词完成：train={len(tr_ids)}（平均 {np.mean([len(x) for x in tr_ids]):.0f} 子词），"
    f"test={len(te_ids)}（平均 {np.mean([len(x) for x in te_ids]):.0f} 子词），耗时 {time.time()-t0:.1f}s")

sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
folds = list(sgkf.split(np.zeros(len(y_tr)), y_tr, np.array(train["url"])))
test_ds = [(te_ids[i], te_mask[i], int(y_te[i])) for i in range(len(y_te))]
test_ld = DataLoader(test_ds, batch_size=16, shuffle=False, collate_fn=make_collate())

oof_probs = np.zeros((len(y_tr), 3), dtype=np.float32)
test_probs_per_fold = []
fold_records = []

for fi, (tri, devi) in enumerate(folds):
    t_fold = time.time()
    set_seed(SEED + fi)
    torch.cuda.empty_cache()
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3, use_kernels=False).to(DEVICE)

    train_ds = [(tr_ids[i], tr_mask[i], int(y_tr[i])) for i in tri]
    dev_ds = [(tr_ids[i], tr_mask[i], int(y_tr[i])) for i in devi]
    train_ld = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=make_collate())
    dev_ld = DataLoader(dev_ds, batch_size=16, shuffle=False, collate_fn=make_collate())

    cnt = np.bincount(y_tr[tri], minlength=3)
    w_inv = (cnt.sum() / (3 * cnt)).astype(np.float32)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(w_inv, device=DEVICE))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, fused=(DEVICE == "cuda"))
    steps = len(train_ld) * EPOCHS
    sch = get_linear_schedule_with_warmup(opt, int(steps * WARMUP_RATIO), steps)

    log(f"[fold {fi+1}/{N_FOLDS}] train={len(tri)} dev={len(devi)} 类别计数={cnt.tolist()} "
        f"权重={[round(float(x), 3) for x in w_inv]} steps={steps}")
    epoch_records, dev_probs_by_ep, test_probs_by_ep = [], [], []
    for ep in range(EPOCHS):
        t0 = time.time()
        model.train()
        tot, nseen = 0.0, 0
        for ids, mask, yb in train_ld:
            ids = ids.to(DEVICE); mask = mask.to(DEVICE); yb = yb.to(DEVICE)
            with amp_ctx():
                logits = model(input_ids=ids, attention_mask=mask).logits
                loss = lossf(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
            tot += float(loss.item()) * len(yb); nseen += len(yb)
        train_time = time.time() - t0
        dev_p = predict_probs(model, dev_ld)
        test_p = predict_probs(model, test_ld)
        dev_pred = dev_p.argmax(1)
        acc = accuracy_score(y_tr[devi], dev_pred)
        mf1 = f1_score(y_tr[devi], dev_pred, average="macro")
        epoch_records.append({"epoch": ep + 1, "train_loss": tot / nseen, "dev_accuracy": float(acc),
                              "dev_macro_f1": float(mf1), "train_time_s": round(train_time, 1)})
        dev_probs_by_ep.append(dev_p); test_probs_by_ep.append(test_p)
        log(f"  [fold {fi+1}] epoch {ep+1}: loss={tot/nseen:.4f} dev Acc={acc:.4f} "
            f"Macro-F1={mf1:.4f} 用时 {train_time:.0f}s")
    best_ep = int(np.argmax([r["dev_macro_f1"] for r in epoch_records]))
    oof_probs[devi] = dev_probs_by_ep[best_ep]
    test_probs_per_fold.append(test_probs_by_ep[best_ep])
    fold_records.append({
        "fold": fi + 1, "n_train": int(len(tri)), "n_dev": int(len(devi)),
        "class_counts_train": cnt.tolist(), "class_weights": [float(x) for x in w_inv],
        "epochs": epoch_records, "best_epoch": best_ep + 1,
        "best_dev_accuracy": epoch_records[best_ep]["dev_accuracy"],
        "best_dev_macro_f1": epoch_records[best_ep]["dev_macro_f1"],
        "fold_time_s": round(time.time() - t_fold, 1),
    })
    log(f"[fold {fi+1}] 选中 epoch {best_ep+1}（dev Macro-F1={epoch_records[best_ep]['dev_macro_f1']:.4f}），"
        f"该折总耗时 {time.time()-t_fold:.0f}s")
    del model, opt, sch, train_ld, dev_ld, train_ds, dev_ds
    gc.collect(); torch.cuda.empty_cache()

# ---------- OOF 与测试集评估 ----------
log("== 汇总：袋外（OOF）与测试集评估 ==")
oof_pred = oof_probs.argmax(1)
oof_res = evaluate(y_tr, oof_pred)
oof_res["name"] = "RoBERTa-base 句对微调（5 折 OOF）"
log(f"[OOF 3448] Acc={oof_res['accuracy']:.4f} Macro-F1={oof_res['macro_f1']:.4f} "
    f"CI95=[{oof_res['macro_f1_ci95'][0]:.4f},{oof_res['macro_f1_ci95'][1]:.4f}]")

test_probs = np.mean(np.stack(test_probs_per_fold, axis=0), axis=0)
test_pred = test_probs.argmax(1)
test_res = evaluate(y_te, test_pred)
test_res["name"] = "RoBERTa-base 句对微调（5 折集成）"
log(f"[测试集 308] Acc={test_res['accuracy']:.4f} Macro-F1={test_res['macro_f1']:.4f} "
    f"CI95=[{test_res['macro_f1_ci95'][0]:.4f},{test_res['macro_f1_ci95'][1]:.4f}]")
for lab, m in test_res["per_class"].items():
    log(f"  {lab}: P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} (n={m['support']})")

per_fold_test = []
for fi, tp in enumerate(test_probs_per_fold):
    pr = tp.argmax(1)
    per_fold_test.append({
        "fold": fi + 1, "accuracy": float(accuracy_score(y_te, pr)),
        "macro_f1": float(f1_score(y_te, pr, average="macro")),
    })
    log(f"  [单折测试] fold {fi+1}: Acc={per_fold_test[-1]['accuracy']:.4f} "
        f"Macro-F1={per_fold_test[-1]['macro_f1']:.4f}")
accs = [r["accuracy"] for r in per_fold_test]; f1s = [r["macro_f1"] for r in per_fold_test]
log(f"  单折测试 均值±标准差：Acc={np.mean(accs):.4f}±{np.std(accs, ddof=1):.4f}，"
    f"Macro-F1={np.mean(f1s):.4f}±{np.std(f1s, ddof=1):.4f}")

save_predictions(os.path.join(OUT_DIR, "predictions_roberta10.csv"), list(range(len(y_te))),
                 y_te, test_pred, test_probs, test["question"], test["answer"])
save_predictions(os.path.join(OUT_DIR, "predictions_roberta10_oof.csv"), list(range(len(y_tr))),
                 y_tr, oof_pred, oof_probs)

# ---------- 图 11：dev 曲线 ----------
fig, ax = plt.subplots(figsize=(6.4, 3.8))
epochs_axis = list(range(1, EPOCHS + 1))
for fi, rec in enumerate(fold_records):
    vals = [e["dev_macro_f1"] for e in rec["epochs"]]
    ax.plot(epochs_axis, vals, marker="o", linewidth=1.3, markersize=4.5, alpha=0.75,
            label=f"fold {fi+1}")
mean_curve = [float(np.mean([r["epochs"][e]["dev_macro_f1"] for r in fold_records])) for e in range(EPOCHS)]
ax.plot(epochs_axis, mean_curve, marker="s", color="#8E1440", linewidth=2.2, markersize=6,
        label="5 折均值")
ax.set_xticks(epochs_axis)
ax.set_xlabel("训练轮数（epoch）")
ax.set_ylabel("验证折 Macro-F1")
ax.set_title("RoBERTa-base 微调：各折验证集 Macro-F1 随轮数变化", fontsize=11)
ax.grid(alpha=0.25, linestyle="--")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig20_roberta10_dev_curve.png"), bbox_inches="tight")
plt.close(fig)


# ---------- 图 12：测试集混淆矩阵 ----------
def plot_cm(cm, title, path, figsize=(5.0, 4.2)):
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(np.array(cm), cmap="Blues")
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels(["CR", "AMB", "CNR"]); ax.set_yticklabels(["CR", "AMB", "CNR"])
    ax.set_xlabel("预测标签"); ax.set_ylabel("真实标签")
    ax.set_title(title, fontsize=11)
    arr = np.array(cm)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(arr[i, j]), ha="center", va="center",
                    color="white" if arr[i, j] > arr.max() / 2 else "black", fontsize=11)
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


plot_cm(test_res["confusion_matrix"],
        "RoBERTa-base 句对微调（5 折集成）混淆矩阵（Macro-F1=%.4f）" % test_res["macro_f1"],
        os.path.join(FIG_DIR, "fig21_roberta10_confusion.png"))

# ---------- 图 13：与基线对比 ----------
def load_json(name):
    import json
    with open(os.path.join(OUT_DIR, name), encoding="utf-8") as f:
        return json.load(f)


metrics = load_json("metrics.json")
compare_keys = ["majority", "tfidf_uni_nocw", "tfidf_uni_balanced", "tfidf_bigram_balanced", "e5"]
compare_names = ["多数类", "TF-IDF\nuni", "TF-IDF\nuni+bal", "TF-IDF\nbi+bal", "E5-small\n+LR"]
compare_acc = [metrics[k]["accuracy"] for k in compare_keys] + [test_res["accuracy"]]
compare_f1 = [metrics[k]["macro_f1"] for k in compare_keys] + [test_res["macro_f1"]]
names = compare_names + ["RoBERTa\n微调"]
x = np.arange(len(names)); width = 0.38
fig, ax = plt.subplots(figsize=(7.6, 3.9))
b1 = ax.bar(x - width / 2, compare_acc, width, label="Accuracy", color="#B9C4CF")
b2 = ax.bar(x + width / 2, compare_f1, width, label="Macro-F1", color="#8E1440")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.3f}",
                ha="center", fontsize=7.8)
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8.5)
ax.set_ylim(0, 0.85); ax.set_ylabel("指标值")
ax.set_title("QEvasion 测试集（308 条）：基线模型与句对微调模型对比", fontsize=11)
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig22_roberta10_compare.png"), bbox_inches="tight")
plt.close(fig)

# ---------- 保存指标 ----------
out = {
    "name": "RoBERTa-base 句对微调",
    "config": {
        "model": MODEL_NAME, "max_length": MAX_LEN, "truncation": "only_second",
        "batch_size": BATCH_SIZE, "lr": LR, "epochs": EPOCHS, "warmup_ratio": WARMUP_RATIO,
        "weight_decay": WEIGHT_DECAY, "optimizer": "AdamW", "scheduler": "linear",
        "loss": "weighted cross-entropy (w_i = N / (C * n_i))", "precision": "bf16 autocast",
        "grad_clip": 1.0, "n_folds": N_FOLDS, "cv": "StratifiedGroupKFold(group=url, seed=42)",
        "seed": SEED, "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__, "transformers": __import__("transformers").__version__,
        "avg_subwords_train": float(np.mean([len(x) for x in tr_ids])),
        "avg_subwords_test": float(np.mean([len(x) for x in te_ids])),
    },
    "folds": fold_records,
    "oof": oof_res,
    "test": test_res,
    "per_fold_test": per_fold_test,
    "per_fold_test_summary": {
        "accuracy_mean": float(np.mean(accs)), "accuracy_std": float(np.std(accs, ddof=1)),
        "macro_f1_mean": float(np.mean(f1s)), "macro_f1_std": float(np.std(f1s, ddof=1)),
    },
    "test_probs_folds": [[round(float(x), 6) for x in row] for row in test_probs],
}
save_json(os.path.join(OUT_DIR, "finetune10_metrics.json"), out)
log("== 句对微调完成 ==")

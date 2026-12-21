# -*- coding: utf-8 -*-
"""迁移任务 QNLI 上的 RoBERTa-base 句对微调与数据效率扩展（10% / 30% / 100%，5 个种子）。

运行：python run_transfer_finetune.py
输出：outputs/transfer_finetune_metrics.json、outputs/predictions_transfer_roberta.csv、
      outputs/transfer_finetune_log.txt，并重绘 figures/fig7_data_efficiency.png 与
      figures/fig8_transfer_compare.png（加入句对微调曲线）。
"""
import os
import sys
import gc
import time
import json
import contextlib

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (SEED, OUT_DIR, FIG_DIR, Tee, log, set_seed, evaluate,
                    save_predictions, save_json, load_adapter_config)

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["figure.dpi"] = 150

sys.stdout = Tee(os.path.join(OUT_DIR, "transfer_finetune_log.txt"))

from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          get_linear_schedule_with_warmup)

MODEL_NAME = os.environ.get("ROBERTA_MODEL", "roberta-base")
MAX_LEN = 256
BATCH_SIZE = 16
LR = 2e-5
EPOCHS = 3
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FRACTIONS = [0.1, 0.3, 1.0]
SEEDS = [42, 43, 44, 45, 46]

log("== 迁移任务 QNLI：RoBERTa-base 句对微调 ==")
log(f"device={DEVICE}, model={MODEL_NAME}, max_len={MAX_LEN}, bs={BATCH_SIZE}, lr={LR}, "
    f"epochs={EPOCHS}, warmup={WARMUP_RATIO}, wd={WEIGHT_DECAY}")

from datasets import load_dataset
# 字段映射与标签映射来自 configs/qnli_adapter.json（0=entailment、1=not_entailment）
ADAPTER = load_adapter_config("qnli_adapter.json")
LABELS_BIN = ADAPTER["label_names"]
qnli = load_dataset(ADAPTER["dataset_name"], ADAPTER.get("config_name", "qnli"))
raw_train = qnli[ADAPTER["splits"]["train"]]
raw_val = qnli[ADAPTER["splits"]["eval"]]
N_TRAIN = ADAPTER["sampling"]["n_train"]
N_VAL = ADAPTER["sampling"]["n_eval"]
tr_idx = np.random.RandomState(ADAPTER["sampling"]["train_seed"]).choice(len(raw_train), N_TRAIN, replace=False)
va_idx = np.random.RandomState(ADAPTER["sampling"]["eval_seed"]).choice(len(raw_val), N_VAL, replace=False)
tr_q = [raw_train[i][ADAPTER["text_a_column"]] for i in tr_idx]
tr_s = [raw_train[i][ADAPTER["text_b_column"]] for i in tr_idx]
va_q = [raw_val[i][ADAPTER["text_a_column"]] for i in va_idx]
va_s = [raw_val[i][ADAPTER["text_b_column"]] for i in va_idx]


def to_ids(rows, indices):
    lmap = ADAPTER["label_mapping"]
    col = ADAPTER["label_column"]
    return np.array([LABELS_BIN.index(lmap[str(rows[i][col])]) for i in indices])


tr_y = to_ids(raw_train, tr_idx)
va_y = to_ids(raw_val, va_idx)
log(f"QNLI 抽样：train={len(tr_y)} 分布={np.bincount(tr_y).tolist()}，"
    f"val={len(va_y)} 分布={np.bincount(va_y).tolist()}")

tok = AutoTokenizer.from_pretrained(MODEL_NAME)


def encode(qs, ss):
    enc = tok(qs, ss, truncation="only_second", max_length=MAX_LEN, padding=False,
              return_attention_mask=True)
    return [np.asarray(x, dtype=np.int64) for x in enc["input_ids"]], \
           [np.asarray(x, dtype=np.int64) for x in enc["attention_mask"]]


t0 = time.time()
tr_ids, tr_mask = encode(tr_q, tr_s)
va_ids, va_mask = encode(va_q, va_s)
log(f"分词完成：train 平均 {np.mean([len(x) for x in tr_ids]):.0f} 子词，"
    f"val 平均 {np.mean([len(x) for x in va_ids]):.0f} 子词，耗时 {time.time()-t0:.1f}s")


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


def predict(model, loader):
    model.eval()
    outs, ys = [], []
    with torch.no_grad():
        for ids, mask, yb in loader:
            with amp_ctx():
                logits = model(input_ids=ids.to(DEVICE), attention_mask=mask.to(DEVICE)).logits
            outs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
            ys.append(yb.numpy())
    return np.concatenate(outs), np.concatenate(ys)


val_ds = [(va_ids[i], va_mask[i], int(va_y[i])) for i in range(N_VAL)]
val_ld = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=make_collate())


def finetune(train_indices, seed, tag):
    t_run = time.time()
    set_seed(seed)
    torch.cuda.empty_cache()
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2, use_kernels=False).to(DEVICE)
    train_ds = [(tr_ids[i], tr_mask[i], int(tr_y[i])) for i in train_indices]
    train_ld = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=make_collate())
    lossf = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY,
                            fused=(DEVICE == "cuda"))
    steps = len(train_ld) * EPOCHS
    sch = get_linear_schedule_with_warmup(opt, int(steps * WARMUP_RATIO), steps)
    curve = []
    probs = None
    for ep in range(EPOCHS):
        model.train()
        for ids, mask, yb in train_ld:
            ids = ids.to(DEVICE); mask = mask.to(DEVICE); yb = yb.to(DEVICE)
            with amp_ctx():
                logits = model(input_ids=ids, attention_mask=mask).logits
                loss = lossf(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
        probs, ys = predict(model, val_ld)
        pred = probs.argmax(1)
        from sklearn.metrics import accuracy_score, f1_score
        acc = float(accuracy_score(ys, pred)); mf1 = float(f1_score(ys, pred, average="macro"))
        curve.append({"epoch": ep + 1, "val_accuracy": acc, "val_macro_f1": mf1})
        log(f"  [{tag}] epoch {ep+1}: val Acc={acc:.4f} Macro-F1={mf1:.4f}")
    log(f"  [{tag}] 用时 {time.time()-t_run:.0f}s（n_train={len(train_indices)}）")
    del model, opt, sch, train_ld, train_ds
    gc.collect(); torch.cuda.empty_cache()
    return probs, ys, curve, time.time() - t_run


def binary_eval(y_true, y_pred):
    res = evaluate(y_true, y_pred, labels=[0, 1], n_boot=1000)
    pc = res["per_class"]
    res["per_class"] = {LABELS_BIN[0]: pc["Clear Reply"], LABELS_BIN[1]: pc["Ambivalent"]}
    return res


# ---------- 全量 4000 条：主迁移结果 ----------
log("== 步骤1：QNLI 全量 4000 条微调（种子 42） ==")
probs_full, ys_full, curve_full, time_full = finetune(np.arange(N_TRAIN), SEED, "QNLI-100%")
pred_full = probs_full.argmax(1)
res_full = binary_eval(va_y, pred_full)
res_full["name"] = "RoBERTa-base 句对微调（QNLI）"
log(f"[QNLI 句对微调] Acc={res_full['accuracy']:.4f} Macro-F1={res_full['macro_f1']:.4f} "
    f"CI95=[{res_full['macro_f1_ci95'][0]:.4f},{res_full['macro_f1_ci95'][1]:.4f}]")
for lab, m in res_full["per_class"].items():
    log(f"  {lab}: P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} (n={m['support']})")
save_predictions(os.path.join(OUT_DIR, "predictions_transfer_roberta.csv"), list(range(N_VAL)),
                 va_y, pred_full, probs_full, labels=LABELS_BIN)

# ---------- 数据效率：10% / 30% / 100%，5 个种子 ----------
log("== 步骤2：QNLI 数据效率（10% / 30% / 100%，5 个种子） ==")
eff = {}
for frac in FRACTIONS:
    key = f"{int(frac * 100)}%"
    n_sub = int(N_TRAIN * frac)
    accs, f1s, runs = [], [], []
    for seed in SEEDS:
        perm = np.random.RandomState(seed).permutation(N_TRAIN)
        idx = perm[:n_sub]
        probs, ys, curve, dt = finetune(idx, seed, f"QNLI-{key}-s{seed}")
        pred = probs.argmax(1)
        r = binary_eval(ys, pred)
        accs.append(r["accuracy"]); f1s.append(r["macro_f1"])
        runs.append({"seed": seed, "accuracy": r["accuracy"], "macro_f1": r["macro_f1"],
                     "time_s": round(dt, 1), "curve": curve})
    eff[key] = {
        "n_train": n_sub, "n_seeds": len(SEEDS),
        "roberta": {
            "accuracy_mean": float(np.mean(accs)), "accuracy_std": float(np.std(accs, ddof=1)),
            "macro_f1_mean": float(np.mean(f1s)), "macro_f1_std": float(np.std(f1s, ddof=1)),
            "macro_f1_runs": [round(x, 4) for x in f1s], "runs": runs,
        },
    }
    log(f"[{key}] n={n_sub} RoBERTa Macro-F1={np.mean(f1s):.4f}±{np.std(f1s, ddof=1):.4f} "
        f"Acc={np.mean(accs):.4f}")

save_json(os.path.join(OUT_DIR, "transfer_finetune_metrics.json"), {
    "config": {"model": MODEL_NAME, "max_length": MAX_LEN, "batch_size": BATCH_SIZE, "lr": LR,
               "epochs": EPOCHS, "warmup_ratio": WARMUP_RATIO, "weight_decay": WEIGHT_DECAY,
               "precision": "bf16 autocast", "optimizer": "AdamW(fused)", "seed": SEED,
               "data_efficiency_seeds": SEEDS, "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"},
    "full": {"metrics": res_full, "curve": curve_full, "time_s": round(time_full, 1)},
    "data_efficiency": eff,
})

# ---------- 重绘 fig7 / fig8（加入句对微调） ----------
with open(os.path.join(OUT_DIR, "transfer_metrics.json"), encoding="utf-8") as f:
    tm = json.load(f)

fracs = [10, 30, 100]
xpos = np.arange(len(fracs))
fig, ax = plt.subplots(figsize=(6.8, 4.1))
for model, color, marker, label, off in (
        ("tfidf", "#8E1440", "o", "TF-IDF + LR", -16),
        ("e5", "#3A6EA5", "s", "冻结 E5-small + LR", 10)):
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

log("== QNLI 句对微调与数据效率完成 ==")

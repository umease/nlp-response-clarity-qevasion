# -*- coding: utf-8 -*-
"""改进模型 2：DeBERTa-v3-base 句对微调（Duluth 方案，SemEval-2026 Task 6）。

方法依据：Syed & Pedersen (2026), "Duluth at SemEval-2026 Task 6: DeBERTa with
LLM-Augmented Data for Unmasking Political Question Evasions", arXiv:2604.20168.
  - 基座 microsoft/deberta-v3-base，句对输入（问题 + 回答，仅对回答截断到 512 子词）；
  - Layer-wise learning rate decay（LLRD）：顶层学习率 3e-5，逐层乘以 alpha=0.9；
  - Focal loss：FL = -alpha_t (1 - p_t)^gamma log(p_t)，gamma=2.0，alpha_t 为逆频率类别权重；
  - 2 个布尔话语特征（肯定式疑问句 affirmative_question、多子问题 multiple_question）
    经 Linear-ReLU-Dropout 后与 [CLS] 池化表示拼接，再送入分类头；
  - AdamW（weight decay 0.01）、梯度裁剪 1.0、余弦调度（15% warmup）、
    有效批大小 32（本机 8 GB 显存下取微批 4 × 梯度累积 8，与原论文有效批一致）、最多 6 轮、按验证集 Macro-F1 早停（patience 3）。

本实现未复现原论文的 LLM 合成数据增强（本机无 LLM API），其余组件按原文设置；
交叉验证沿用本作业统一的 5 折按采访 url 分组划分，测试集取 5 折最佳模型概率平均。

运行：python run_duluth.py
输出：outputs/duluth_metrics.json、outputs/predictions_deberta.csv、
      outputs/predictions_deberta_oof.csv、outputs/duluth_log.txt、figures/fig15~fig16
"""
import os
import sys
import re
import gc
import json
import math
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

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["figure.dpi"] = 150

sys.stdout = Tee(os.path.join(OUT_DIR, "duluth_log.txt"))

from transformers import (AutoTokenizer, AutoModel,
                          get_cosine_schedule_with_warmup)

MODEL_NAME = "microsoft/deberta-v3-base"
MAX_LEN = 512
BATCH_SIZE = 4
GRAD_ACCUM = 8
LR = 3e-5
LLRD_ALPHA = 0.9
FOCAL_GAMMA = 2.0
EPOCHS = int(os.environ.get("DULUTH_EPOCHS", "6"))
WARMUP_RATIO = 0.15
WEIGHT_DECAY = 0.01
PATIENCE = 3
N_FOLDS = int(os.environ.get("DULUTH_FOLDS", "5"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- 布尔话语特征 ----------------
AUX = {"is", "are", "was", "were", "am", "do", "does", "did", "have", "has", "had",
       "will", "would", "can", "could", "should", "may", "might", "must", "shall",
       "isn't", "aren't", "wasn't", "weren't", "don't", "doesn't", "didn't",
       "haven't", "hasn't", "hadn't", "won't", "wouldn't", "can't", "couldn't",
       "shouldn't", "mustn't", "shan't"}
INTERROG = r"(will|would|do|does|did|are|is|was|were|can|could|have|has|had|should|may|might|must|what|how|why|when|where|who|whom|whose|which)"


def discourse_features(question):
    """返回 [affirmative_question, multiple_questions] 两个 0/1 特征。

    原文未给出形式化定义，这里采用可复现的近似：
      - affirmative_question：问题以助动词/情态动词开头（即肯定式一般疑问句）；
      - multiple_questions：问题含两个及以上问号/分句，或含 "and" 连接的第二个疑问小句。
    """
    q = str(question).strip().lower()
    words = re.findall(r"[a-z']+", q)
    yes_no = 1.0 if (words and words[0] in AUX) else 0.0
    parts = [s for s in re.split(r"\?|;", q) if s.strip()]
    multi = 0.0
    if len(parts) >= 2:
        multi = 1.0
    elif re.search(r"\band\b[^?]*\b" + INTERROG + r"\b", q):
        multi = 1.0
    return [yes_no, multi]


def extract_features(questions):
    return np.array([discourse_features(q) for q in questions], dtype=np.float32)


# ---------------- 模型：DeBERTa + 特征分支 + 分类头 ----------------
class DebertaWithFeatures(nn.Module):
    def __init__(self, model_name, n_features=2, feat_dim=16, dropout=0.1, n_labels=3):
        super().__init__()
        # 缓存检查点为 fp16，必须显式以 fp32 加载（fp16 下 AdamW 会溢出/NaN）
        self.encoder = AutoModel.from_pretrained(model_name, use_kernels=False,
                                                 attn_implementation="eager",
                                                 dtype=torch.float32)
        hidden = self.encoder.config.hidden_size
        self.feat = nn.Sequential(nn.Linear(n_features, feat_dim), nn.ReLU(), nn.Dropout(dropout))
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden + feat_dim, n_labels)

    def forward(self, input_ids, attention_mask, feats, token_type_ids=None):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                           token_type_ids=token_type_ids)
        cls = out.last_hidden_state[:, 0, :]
        h = torch.cat([self.drop(cls), self.feat(feats)], dim=-1)
        return self.classifier(h)


def build_llrd_optimizer(model, base_lr, alpha, weight_decay):
    """LLRD：分类头与特征分支用 base_lr，第 i 层乘 alpha^(L-1-i)，嵌入乘 alpha^L。"""
    n_layers = model.encoder.config.num_hidden_layers
    buckets = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("classifier") or name.startswith("feat"):
            key_lr = ("head", n_layers)
        elif name.startswith("encoder.encoder.layer."):
            i = int(name.split(".")[3])
            key_lr = ("layer", i)
        else:
            key_lr = ("emb", -1)
        if key_lr[0] == "head":
            lr = base_lr
        elif key_lr[0] == "layer":
            lr = base_lr * (alpha ** (n_layers - 1 - key_lr[1]))
        else:
            lr = base_lr * (alpha ** n_layers)
        decay = 0.0 if p.ndim <= 1 or name.endswith(".bias") else weight_decay
        buckets.setdefault((round(lr, 10), decay), []).append(p)
    groups = []
    for (lr, decay), params in sorted(buckets.items(), key=lambda kv: -kv[0][0]):
        groups.append({"params": params, "lr": lr, "weight_decay": decay})
    return torch.optim.AdamW(groups, lr=base_lr, fused=(DEVICE == "cuda"))


def focal_loss(logits, y, weight, gamma):
    logp = torch.nn.functional.log_softmax(logits.float(), dim=-1)
    logpt = logp.gather(1, y.view(-1, 1)).squeeze(1)
    pt = logpt.exp()
    at = weight[y]
    return (-at * ((1.0 - pt) ** gamma) * logpt).mean()


def amp_ctx():
    if DEVICE == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def make_collate():
    def collate(batch):
        m = max(len(b[0]) for b in batch)
        ids = torch.zeros(len(batch), m, dtype=torch.long)
        mask = torch.zeros(len(batch), m, dtype=torch.long)
        ttype = torch.zeros(len(batch), m, dtype=torch.long)
        feats = torch.zeros(len(batch), 2, dtype=torch.float32)
        for i, (a, b, t, f, _) in enumerate(batch):
            n = len(a)
            ids[i, :n] = torch.from_numpy(a)
            mask[i, :n] = torch.from_numpy(b)
            ttype[i, :n] = torch.from_numpy(t)
            feats[i] = torch.from_numpy(f)
        ys = torch.tensor([b[4] for b in batch], dtype=torch.long)
        return ids, mask, ttype, feats, ys
    return collate


def predict_probs(model, loader):
    model.eval()
    outs = []
    with torch.no_grad():
        for ids, mask, ttype, feats, _ in loader:
            with amp_ctx():
                logits = model(input_ids=ids.to(DEVICE), attention_mask=mask.to(DEVICE),
                               token_type_ids=ttype.to(DEVICE), feats=feats.to(DEVICE))
            outs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(outs)


log("== 改进模型 2：DeBERTa-v3-base 句对微调（Duluth 方案） ==")
log(f"device={DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}), "
    f"torch={torch.__version__}, transformers={__import__('transformers').__version__}, model={MODEL_NAME}")
log(f"max_len={MAX_LEN}, batch={BATCH_SIZE} x accum={GRAD_ACCUM} (有效 {BATCH_SIZE*GRAD_ACCUM}), "
    f"lr={LR}, llrd_alpha={LLRD_ALPHA}, focal_gamma={FOCAL_GAMMA}, epochs={EPOCHS}, "
    f"warmup={WARMUP_RATIO}, weight_decay={WEIGHT_DECAY}, patience={PATIENCE}, folds={N_FOLDS}")

data = load_qevasion()
train, test = data["train"], data["test"]
y_tr, y_te = train["y"], test["y"]

tok = AutoTokenizer.from_pretrained(MODEL_NAME)


def encode_pairs(questions, answers, indices):
    enc = tok([questions[i] for i in indices], [answers[i] for i in indices],
              truncation="only_second", max_length=MAX_LEN, padding=False,
              return_attention_mask=True, return_token_type_ids=True)
    ids = [np.asarray(x, dtype=np.int64) for x in enc["input_ids"]]
    mask = [np.asarray(x, dtype=np.int64) for x in enc["attention_mask"]]
    ttype = [np.asarray(x, dtype=np.int64) for x in enc["token_type_ids"]]
    return ids, mask, ttype


t0 = time.time()
tr_ids, tr_mask, tr_tt = encode_pairs(train["question"], train["answer"], range(train["n"]))
te_ids, te_mask, te_tt = encode_pairs(test["question"], test["answer"], range(test["n"]))
tr_feats = extract_features(train["question"])
te_feats = extract_features(test["question"])
log(f"分词完成：train={len(tr_ids)}（平均 {np.mean([len(x) for x in tr_ids]):.0f} 子词），"
    f"test={len(te_ids)}（平均 {np.mean([len(x) for x in te_ids]):.0f} 子词），耗时 {time.time()-t0:.1f}s")
log(f"布尔话语特征：affirmative_question 训练集占比 {tr_feats[:,0].mean():.3f}、测试集 {te_feats[:,0].mean():.3f}；"
    f"multiple_questions 训练集占比 {tr_feats[:,1].mean():.3f}、测试集 {te_feats[:,1].mean():.3f}")

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
all_folds = list(sgkf.split(np.zeros(len(y_tr)), y_tr, np.array(train["url"])))
folds = all_folds[:N_FOLDS]
test_ds = [(te_ids[i], te_mask[i], te_tt[i], te_feats[i], int(y_te[i])) for i in range(len(y_te))]
test_ld = DataLoader(test_ds, batch_size=8, shuffle=False, collate_fn=make_collate())

oof_probs = np.zeros((len(y_tr), 3), dtype=np.float32)
oof_seen = np.zeros(len(y_tr), dtype=bool)
test_probs_per_fold = []
fold_records = []

for fi, (tri, devi) in enumerate(folds):
    t_fold = time.time()
    set_seed(SEED + fi)
    torch.cuda.empty_cache()
    model = DebertaWithFeatures(MODEL_NAME).to(DEVICE)
    train_ds = [(tr_ids[i], tr_mask[i], tr_tt[i], tr_feats[i], int(y_tr[i])) for i in tri]
    dev_ds = [(tr_ids[i], tr_mask[i], tr_tt[i], tr_feats[i], int(y_tr[i])) for i in devi]
    train_ld = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=make_collate())
    dev_ld = DataLoader(dev_ds, batch_size=8, shuffle=False, collate_fn=make_collate())

    cnt = np.bincount(y_tr[tri], minlength=3)
    w_inv = (cnt.sum() / (3 * cnt)).astype(np.float32)
    w_t = torch.tensor(w_inv, device=DEVICE)
    opt = build_llrd_optimizer(model, LR, LLRD_ALPHA, WEIGHT_DECAY)
    steps_per_epoch = math.ceil(len(train_ld) / GRAD_ACCUM)
    total_steps = steps_per_epoch * EPOCHS
    sch = get_cosine_schedule_with_warmup(opt, int(total_steps * WARMUP_RATIO), total_steps)

    log(f"[fold {fi+1}/{len(folds)}] train={len(tri)} dev={len(devi)} 类别计数={cnt.tolist()} "
        f"权重={[round(float(x), 3) for x in w_inv]} steps/epoch={steps_per_epoch}")
    epoch_records, dev_probs_by_ep, test_probs_by_ep = [], [], []
    best_f1, best_ep, bad_epochs = -1.0, 0, 0
    for ep in range(EPOCHS):
        t0 = time.time()
        model.train()
        tot, nseen = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for step, (ids, mask, ttype, feats, yb) in enumerate(train_ld, 1):
            ids = ids.to(DEVICE); mask = mask.to(DEVICE); ttype = ttype.to(DEVICE)
            feats = feats.to(DEVICE); yb = yb.to(DEVICE)
            with amp_ctx():
                logits = model(input_ids=ids, attention_mask=mask,
                               token_type_ids=ttype, feats=feats)
            loss = focal_loss(logits, yb, w_t, FOCAL_GAMMA) / GRAD_ACCUM
            loss.backward()
            if step % GRAD_ACCUM == 0 or step == len(train_ld):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
            tot += float(loss.item()) * GRAD_ACCUM * len(yb); nseen += len(yb)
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
        if mf1 > best_f1 + 1e-4:
            best_f1, best_ep, bad_epochs = mf1, ep, 0
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                log(f"  [fold {fi+1}] 早停：连续 {PATIENCE} 轮未提升，最佳 epoch {best_ep+1}")
                break
    oof_probs[devi] = dev_probs_by_ep[best_ep]
    oof_seen[devi] = True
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
oof_idx = np.where(oof_seen)[0]
oof_res = evaluate(y_tr[oof_idx], oof_probs[oof_idx].argmax(1))
oof_res["name"] = f"DeBERTa-v3-base 句对微调（{len(folds)} 折 OOF，n={len(oof_idx)}）"
log(f"[OOF {len(oof_idx)}] Acc={oof_res['accuracy']:.4f} Macro-F1={oof_res['macro_f1']:.4f} "
    f"CI95=[{oof_res['macro_f1_ci95'][0]:.4f},{oof_res['macro_f1_ci95'][1]:.4f}]")

test_probs = np.mean(np.stack(test_probs_per_fold, axis=0), axis=0)
test_pred = test_probs.argmax(1)
test_res = evaluate(y_te, test_pred)
test_res["name"] = "DeBERTa-v3-base 句对微调（Duluth 方案，5 折集成）"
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

save_predictions(os.path.join(OUT_DIR, "predictions_deberta.csv"), list(range(len(y_te))),
                 y_te, test_pred, test_probs, test["question"], test["answer"])
save_predictions(os.path.join(OUT_DIR, "predictions_deberta_oof.csv"), list(range(len(y_tr))),
                 y_tr, oof_probs.argmax(1), oof_probs)

# ---------- 图 15：dev 曲线 ----------
max_ep = max(len(r["epochs"]) for r in fold_records)
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for fi, rec in enumerate(fold_records):
    vals = [e["dev_macro_f1"] for e in rec["epochs"]]
    ax.plot(range(1, len(vals) + 1), vals, marker="o", linewidth=1.3, markersize=4.5, alpha=0.75,
            label=f"fold {fi+1}")
mean_curve = [float(np.mean([r["epochs"][e]["dev_macro_f1"] for r in fold_records if e < len(r["epochs"])]))
              for e in range(max_ep)]
ax.plot(range(1, max_ep + 1), mean_curve, marker="s", color="#8E1440", linewidth=2.2, markersize=6,
        label="均值")
ax.set_xticks(range(1, max_ep + 1))
ax.set_xlabel("训练轮数（epoch）")
ax.set_ylabel("验证折 Macro-F1")
ax.set_title("DeBERTa-v3-base（Duluth 方案）：各折验证集 Macro-F1 随轮数变化", fontsize=10.5)
ax.grid(alpha=0.25, linestyle="--")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig15_deberta_dev_curve.png"), bbox_inches="tight")
plt.close(fig)

# ---------- 图 16：测试集混淆矩阵 ----------
fig, ax = plt.subplots(figsize=(5.0, 4.2))
cm = np.array(test_res["confusion_matrix"])
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(3)); ax.set_yticks(range(3))
ax.set_xticklabels(["CR", "AMB", "CNR"]); ax.set_yticklabels(["CR", "AMB", "CNR"])
ax.set_xlabel("预测标签"); ax.set_ylabel("真实标签")
ax.set_title("DeBERTa-v3-base 句对微调（5 折集成）混淆矩阵（Macro-F1=%.4f）" % test_res["macro_f1"], fontsize=10)
for i in range(3):
    for j in range(3):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11)
fig.colorbar(im, fraction=0.046, pad=0.04)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig16_deberta_confusion.png"), bbox_inches="tight")
plt.close(fig)

# ---------- 保存指标 ----------
out = {
    "name": "DeBERTa-v3-base 句对微调（Duluth 方案）",
    "config": {
        "model": MODEL_NAME, "max_length": MAX_LEN, "truncation": "only_second",
        "batch_size": BATCH_SIZE, "grad_accum": GRAD_ACCUM, "effective_batch": BATCH_SIZE * GRAD_ACCUM,
        "lr": LR, "llrd_alpha": LLRD_ALPHA, "focal_gamma": FOCAL_GAMMA, "epochs": EPOCHS,
        "patience": PATIENCE, "warmup_ratio": WARMUP_RATIO, "weight_decay": WEIGHT_DECAY,
        "optimizer": "AdamW (fused)", "scheduler": "cosine with warmup",
        "loss": "focal loss, gamma=2, alpha_t=inverse-frequency class weight",
        "features": ["affirmative_question", "multiple_questions"],
        "feature_branch": "Linear(2->16)-ReLU-Dropout(0.1) concat [CLS] -> Linear(784->3)",
        "llm_augmentation": "not reproduced (no LLM API in this environment)",
        "precision": "bf16 autocast", "grad_clip": 1.0, "n_folds": len(folds),
        "cv": "StratifiedGroupKFold(group=url, seed=42)", "seed": SEED,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__, "transformers": __import__("transformers").__version__,
        "avg_subwords_train": float(np.mean([len(x) for x in tr_ids])),
        "avg_subwords_test": float(np.mean([len(x) for x in te_ids])),
        "feature_share_train": [float(x) for x in tr_feats.mean(0)],
        "feature_share_test": [float(x) for x in te_feats.mean(0)],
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
save_json(os.path.join(OUT_DIR, "duluth_metrics.json"), out)
log("== DeBERTa（Duluth 方案）微调完成 ==")

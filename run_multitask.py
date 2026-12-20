# -*- coding: utf-8 -*-
"""RoBERTa-base 多任务句对微调：Clarity 3 类 + Evasion 9 类辅助任务。

在 run_finetune.py 的句对微调（问题 + 回答，仅对回答截断到 512）基础上，增加 9 类
回避策略辅助头（训练集自带 evasion_label），主任务仍为 3 类 Clarity。
运行：MT_FOLDS=1 python run_multitask.py（冒烟） / python run_multitask.py（5 折）
输出：outputs/multitask_metrics.json、predictions_multitask.csv、predictions_multitask_oof.csv
"""
import os, sys, gc, json, time, contextlib
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, accuracy_score
from common import (SEED, OUT_DIR, Tee, log, set_seed, load_qevasion, evaluate,
                    save_predictions, save_json)
sys.stdout = Tee(os.path.join(OUT_DIR, "multitask_log.txt"))
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup

MODEL_NAME = os.environ.get("MT_MODEL", "roberta-base")
MAX_LEN = int(os.environ.get("MT_MAXLEN", "512"))
BATCH_SIZE = int(os.environ.get("MT_BATCH", "8"))
LR = float(os.environ.get("MT_LR", "2e-5"))
EPOCHS = int(os.environ.get("MT_EPOCHS", "6"))
N_FOLDS = int(os.environ.get("MT_FOLDS", "5"))
RUN_FOLDS = int(os.environ.get("MT_RUN_FOLDS", str(N_FOLDS)))
EV_W = float(os.environ.get("MT_EV_W", "0.5"))
CLS_WEIGHTED = os.environ.get("MT_WEIGHTED", "1") == "1"
EV_WEIGHTED = os.environ.get("MT_EV_WEIGHTED", "0") == "1"
SEED0 = int(os.environ.get("MT_SEED", str(SEED)))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EVASION = ["Explicit", "General", "Partial/half-answer", "Deflection", "Dodging", "Implicit",
           "Claims ignorance", "Clarification", "Declining to answer"]
E2I = {x: i for i, x in enumerate(EVASION)}


def amp_ctx():
    return torch.autocast("cuda", dtype=torch.bfloat16) if DEVICE == "cuda" else contextlib.nullcontext()


class MultiHead(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(name, dtype=torch.float32, use_kernels=False)
        h = self.encoder.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.cls = nn.Linear(h, 3)
        self.ev = nn.Linear(h, 9)
    def forward(self, ids, mask, tt=None):
        out = self.encoder(input_ids=ids, attention_mask=mask, token_type_ids=tt)
        v = self.drop(out.last_hidden_state[:, 0, :])
        return self.cls(v), self.ev(v)


data = load_qevasion(); train, test = data["train"], data["test"]
y_tr, y_te = train["y"], test["y"]
ev_tr = np.array([E2I[x] for x in train["evasion"]], int)
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
def enc(qs, ans):
    e = tok(qs, ans, truncation="only_second", max_length=MAX_LEN, padding=False,
            return_attention_mask=True, return_token_type_ids=True)
    return ([np.asarray(x, np.int64) for x in e["input_ids"]],
            [np.asarray(x, np.int64) for x in e["attention_mask"]],
            [np.asarray(x, np.int64) for x in e["token_type_ids"]])
tr_ids, tr_mask, tr_tt = enc(train["question"], train["answer"])
te_ids, te_mask, te_tt = enc(test["question"], test["answer"])
def make_collate():
    def collate(batch):
        m = max(len(b[0]) for b in batch)
        ids = torch.zeros(len(batch), m, dtype=torch.long); mask = torch.zeros_like(ids); tt = torch.zeros_like(ids)
        for i, (a, b, t, *_) in enumerate(batch):
            n = len(a); ids[i, :n] = torch.from_numpy(a); mask[i, :n] = torch.from_numpy(b); tt[i, :n] = torch.from_numpy(t)
        return ids, mask, tt, torch.tensor([b[3] for b in batch]), torch.tensor([b[4] for b in batch])
    return collate
EV2CLS = torch.tensor([0, 1, 1, 1, 1, 1, 2, 2, 2], dtype=torch.long)

def predict_both(model, loader):
    model.eval(); oc, oe = [], []
    with torch.no_grad():
        for ids, mask, tt, yc, ye in loader:
            with amp_ctx():
                lc, le = model(ids.to(DEVICE), mask.to(DEVICE), tt.to(DEVICE))
            oc.append(torch.softmax(lc.float(), -1).cpu().numpy())
            oe.append(torch.softmax(le.float(), -1).cpu().numpy())
    return np.concatenate(oc), np.concatenate(oe)

def ev_map(pe):
    out = np.zeros((len(pe), 3), dtype=np.float64)
    for j, c in enumerate(EV2CLS.tolist()):
        out[:, c] += pe[:, j]
    return out

def predict(model, loader):
    pc, _ = predict_both(model, loader)
    return pc

sgkf = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED0)
folds = list(sgkf.split(np.zeros(len(y_tr)), y_tr, np.array(train["url"])))[:RUN_FOLDS]
test_ld = DataLoader([(te_ids[i], te_mask[i], te_tt[i], int(y_te[i]), 0) for i in range(len(y_te))],
                     batch_size=16, shuffle=False, collate_fn=make_collate())
log(f"== RoBERTa 多任务微调 model={MODEL_NAME} lr={LR} epochs={EPOCHS} ev_w={EV_W} weighted={CLS_WEIGHTED}/{EV_WEIGHTED} folds={len(folds)} ==")
oof = np.zeros((len(y_tr), 3), np.float32); oof_evmap = np.zeros((len(y_tr), 3), np.float32)
seen = np.zeros(len(y_tr), bool)
test_folds, test_folds_cls, test_folds_evmap, recs = [], [], [], []
for fi, (tri, devi) in enumerate(folds):
    tf = time.time(); set_seed(SEED0 + fi); torch.cuda.empty_cache()
    model = MultiHead(MODEL_NAME).to(DEVICE)
    train_ld = DataLoader([(tr_ids[i], tr_mask[i], tr_tt[i], int(y_tr[i]), int(ev_tr[i])) for i in tri],
                          batch_size=BATCH_SIZE, shuffle=True, collate_fn=make_collate())
    dev_ld = DataLoader([(tr_ids[i], tr_mask[i], tr_tt[i], int(y_tr[i]), int(ev_tr[i])) for i in devi],
                        batch_size=16, shuffle=False, collate_fn=make_collate())
    cnt = np.bincount(y_tr[tri], minlength=3); w = torch.tensor((cnt.sum() / (3 * cnt)).astype(np.float32), device=DEVICE)
    cnt_e = np.bincount(ev_tr[tri], minlength=9); we = torch.tensor((cnt_e.sum() / (9 * np.maximum(cnt_e, 1))).astype(np.float32), device=DEVICE)
    lc_f = nn.CrossEntropyLoss(weight=w if CLS_WEIGHTED else None)
    le_f = nn.CrossEntropyLoss(weight=we if EV_WEIGHTED else None)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01, fused=True)
    steps = len(train_ld) * EPOCHS
    sch = get_linear_schedule_with_warmup(opt, int(steps * 0.1), steps)
    best_f1, best_ep, best_dev, best_test = -1, 0, None, None
    er = []
    for ep in range(EPOCHS):
        model.train(); tot = 0; nb = 0
        for ids, mask, tt, yc, ye in train_ld:
            opt.zero_grad(set_to_none=True)
            with amp_ctx():
                lc, le = model(ids.to(DEVICE), mask.to(DEVICE), tt.to(DEVICE))
                loss = lc_f(lc.float(), yc.to(DEVICE)) + EV_W * le_f(le.float(), ye.to(DEVICE))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); tot += float(loss.detach()); nb += 1
        dpc, dpe = predict_both(model, dev_ld)
        dp = dpc
        df1 = f1_score(y_tr[devi], dp.argmax(1), average="macro")
        er.append({"epoch": ep + 1, "train_loss": tot / nb, "dev_macro_f1": float(df1),
                   "dev_accuracy": float(accuracy_score(y_tr[devi], dp.argmax(1)))})
        log(f"[fold {fi+1}] ep {ep+1} loss={tot/nb:.4f} dev_f1={df1:.4f} ({time.time()-tf:.0f}s)")
        if df1 > best_f1 + 1e-4:
            best_f1, best_ep, best_dev = df1, ep + 1, dp
            best_dev_pair = (dpc, dpe)
            best_test_pair = predict_both(model, test_ld)
    # 在验证折上选择 clarity 头与 evasion 映射的混合权重
    dpc, dpe = best_dev_pair
    dpem = ev_map(dpe)
    bw, bf = 0.0, best_f1
    for w in np.arange(0, 1.01, 0.1):
        f = f1_score(y_tr[devi], ((1 - w) * dpc + w * dpem).argmax(1), average="macro")
        if f > bf + 1e-6:
            bf, bw = f, float(w)
    oof[devi] = (1 - bw) * dpc + bw * dpem
    oof_evmap[devi] = dpem
    seen[devi] = True
    tpc, tpe = best_test_pair
    test_folds.append((1 - bw) * tpc + bw * ev_map(tpe))
    test_folds_cls.append(tpc)
    test_folds_evmap.append(ev_map(tpe))
    recs.append({"fold": fi + 1, "best_epoch": best_ep, "best_dev_macro_f1": float(best_f1),
                 "ev_blend_w": bw, "blended_dev_macro_f1": float(bf), "epochs": er})
    log(f"[fold {fi+1}] best ep={best_ep} dev_f1={best_f1:.4f}")
    del model, opt, train_ld, dev_ld; gc.collect(); torch.cuda.empty_cache()

test_probs = np.mean(test_folds, axis=0)
if RUN_FOLDS == N_FOLDS:
    oof_res = evaluate(y_tr, oof.argmax(1)); te_res = evaluate(y_te, test_probs.argmax(1))
    log(f"[OOF] Acc={oof_res['accuracy']:.4f} F1={oof_res['macro_f1']:.4f}")
    log(f"[TEST] Acc={te_res['accuracy']:.4f} F1={te_res['macro_f1']:.4f} CM={te_res['confusion_matrix']}")
    save_predictions(os.path.join(OUT_DIR, "predictions_multitask.csv"), list(range(len(y_te))),
                     y_te, test_probs.argmax(1), test_probs, test["question"], test["answer"])
    save_predictions(os.path.join(OUT_DIR, "predictions_multitask_oof.csv"), list(range(len(y_tr))),
                     y_tr, oof.argmax(1), oof)
    te_cls = evaluate(y_te, np.mean(test_folds_cls, axis=0).argmax(1))
    te_ev = evaluate(y_te, np.mean(test_folds_evmap, axis=0).argmax(1))
    log(f"[TEST clarity-head] Acc={te_cls['accuracy']:.4f} F1={te_cls['macro_f1']:.4f}")
    log(f"[TEST evasion-map ] Acc={te_ev['accuracy']:.4f} F1={te_ev['macro_f1']:.4f}")
    save_json(os.path.join(OUT_DIR, "multitask_metrics.json"),
              {"config": {"model": MODEL_NAME, "lr": LR, "epochs": EPOCHS, "ev_w": EV_W,
                          "cls_weighted": CLS_WEIGHTED, "ev_weighted": EV_WEIGHTED, "seed": SEED0},
               "folds": recs, "oof": oof_res, "test": te_res,
               "test_clarity_head": te_cls, "test_evasion_map": te_ev})
else:
    log(f"[partial {RUN_FOLDS}/{N_FOLDS}] test acc={accuracy_score(y_te,test_probs.argmax(1)):.4f} "
        f"f1={f1_score(y_te,test_probs.argmax(1),average='macro'):.4f}")
    log(f"[partial] seen OOF rows={seen.sum()} f1={f1_score(y_tr[seen], oof[seen].argmax(1), average='macro'):.4f}")

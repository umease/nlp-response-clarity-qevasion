# -*- coding: utf-8 -*-
"""对 RoBERTa 句对微调模型做分组与错误结构分析，供报告引用。

运行：python analyze_roberta.py
输出：outputs/roberta_analysis.json、outputs/roberta_errors.txt
"""
import os
import sys
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from common import (SEED, LABELS, ID2LABEL, OUT_DIR, Tee, log, load_qevasion, evaluate, save_json)

sys.stdout = Tee(os.path.join(OUT_DIR, "roberta_analysis_log.txt"))


def read_probs(name):
    df = pd.read_csv(os.path.join(OUT_DIR, name), encoding="utf-8")
    return df, df.iloc[:, 4:7].to_numpy(dtype=float)


d = load_qevasion()
tr, te = d["train"], d["test"]
y_te = te["y"]

rob_df, rob_p = read_probs("predictions_roberta.csv")
e5_df, e5_p = read_probs("predictions_e5.csv")
tf_df, tf_p = read_probs("predictions_tfidf.csv")
rob_pred, e5_pred, tf_pred = rob_p.argmax(1), e5_p.argmax(1), tf_p.argmax(1)

out = {"n_test": int(len(y_te))}

# 1) 同源采访分组
train_urls = set(tr["url"])
overlap = np.array([u in train_urls for u in te["url"]])
for tag, pred in (("roberta", rob_pred), ("e5", e5_pred), ("tfidf", tf_pred)):
    for gname, mask in (("overlap", overlap), ("disjoint", ~overlap)):
        r = evaluate(y_te[mask], pred[mask], n_boot=500)
        out[f"{tag}_{gname}"] = {"n": int(mask.sum()), "accuracy": r["accuracy"],
                                 "macro_f1": r["macro_f1"], "macro_f1_ci95": r["macro_f1_ci95"]}
        log(f"[{tag}/{gname}] n={mask.sum()} Acc={r['accuracy']:.4f} Macro-F1={r['macro_f1']:.4f}")

# 2) 错误结构与修正关系
cm = out["roberta_cm"] = np.zeros((3, 3), dtype=int)
for t, p in zip(y_te, rob_pred):
    cm[t, p] += 1
out["roberta_cm"] = cm.tolist()
err_rob = rob_pred != y_te
err_e5 = e5_pred != y_te
err_tf = tf_pred != y_te
out["errors"] = {
    "roberta": int(err_rob.sum()), "e5": int(err_e5.sum()), "tfidf": int(err_tf.sum()),
    "cr_amb_confusion_roberta": int(cm[0, 1] + cm[1, 0]),
    "cr_amb_share_roberta": float((cm[0, 1] + cm[1, 0]) / max(1, err_rob.sum())),
    "cnr_recall_roberta": float(cm[2, 2] / max(1, cm[2].sum())),
    "roberta_fixes_e5": int((err_e5 & ~err_rob).sum()),
    "e5_fixes_roberta": int((err_rob & ~err_e5).sum()),
    "roberta_fixes_tfidf": int((err_tf & ~err_rob).sum()),
    "tfidf_fixes_roberta": int((err_rob & ~err_tf).sum()),
    "roberta_fixes_both": int((err_e5 & err_tf & ~err_rob).sum()),
    "both_fix_roberta": int((err_rob & ~err_e5 & ~err_tf).sum()),
}
log("错误结构：" + json.dumps(out["errors"], ensure_ascii=False))

# 3) 按长度分组错误率
a_len = np.array([len(a.split()) for a in te["answer"]])
for tag, pred in (("roberta", rob_pred), ("e5", e5_pred), ("tfidf", tf_pred)):
    err = pred != y_te
    short = a_len <= 150
    long_ = a_len > 400
    out[f"{tag}_length"] = {
        "short_n": int(short.sum()), "short_err": float(err[short].mean()),
        "long_n": int(long_.sum()), "long_err": float(err[long_].mean()),
    }
    log(f"[{tag} 长度] <=150 词: {err[short].mean():.3f} (n={short.sum()}); >400 词: {err[long_].mean():.3f} (n={long_.sum()})")

# 4) 写出 RoBERTa 误判样本清单（按置信度从高到低）
rows = []
for i in np.where(err_rob)[0]:
    rows.append((float(rob_p[i].max()), i, ID2LABEL[int(y_te[i])], ID2LABEL[int(rob_pred[i])],
                 ID2LABEL[int(e5_pred[i])], ID2LABEL[int(tf_pred[i])],
                 te["question"][i], te["answer"][i]))
rows.sort(reverse=True)
with open(os.path.join(OUT_DIR, "roberta_errors.txt"), "w", encoding="utf-8") as f:
    for conf, i, gold, pred, pe5, ptf, q, a in rows:
        f.write(f"#{i} conf={conf:.3f} gold={gold} pred={pred} | E5={pe5} TFIDF={ptf}\n")
        f.write(f"Q: {q}\nA: {a[:600]}\n{'-'*80}\n")
log(f"RoBERTa 误判 {len(rows)} 条，已写出 outputs/roberta_errors.txt")
save_json(os.path.join(OUT_DIR, "roberta_analysis.json"), out)

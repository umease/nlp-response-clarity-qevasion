# -*- coding: utf-8 -*-
"""交互式测试：输入英文问题与回答，查看基分类器、验证器与双视图融合的判定。

用法（在实验代码目录下）：
    python demo.py

首次运行会训练并缓存模型到 outputs/models/，之后直接加载。
"""
import os
import sys
import json
import pickle
import numpy as np

from common import (SEED, LABELS, ID2LABEL, LABEL2ID, OUT_DIR, log, set_seed,
                    load_qevasion, pair_text)

set_seed(SEED)
MODEL_DIR = os.path.join(OUT_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)
BASE_PATH = os.path.join(MODEL_DIR, "base_e5_lr.pkl")
VEC_PATH = os.path.join(MODEL_DIR, "verifier_tfidf_vec.pkl")
VER_PATH = os.path.join(MODEL_DIR, "verifier_tfidf_lr.pkl")

# 融合权重取自袋外选择结果；若尚未运行 run_innovation.py 则使用 0.25
W_E5 = 0.25
metric_path = os.path.join(OUT_DIR, "innovation_metrics.json")
if os.path.exists(metric_path):
    try:
        with open(metric_path, encoding="utf-8") as f:
            W_E5 = json.load(f)["oof"]["fusion_selected"]["w_e5"]
    except Exception:
        pass


def train_and_save():
    from sentence_transformers import SentenceTransformer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    print("首次运行，正在训练基分类器与验证器……")
    data = load_qevasion()
    train = data["train"]
    st = SentenceTransformer("intfloat/e5-small-v2")
    st.max_seq_length = 512
    emb = st.encode(["query: " + q + " passage: " + a for q, a in zip(train["question"], train["answer"])],
                    normalize_embeddings=True, show_progress_bar=False, batch_size=64)
    base = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=SEED)
    base.fit(emb, train["y"])
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
    X = vec.fit_transform(pair_text(train["question"], train["answer"]))
    ver = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=SEED)
    ver.fit(X, train["y"])
    with open(BASE_PATH, "wb") as f:
        pickle.dump(base, f)
    with open(VEC_PATH, "wb") as f:
        pickle.dump(vec, f)
    with open(VER_PATH, "wb") as f:
        pickle.dump(ver, f)
    return st, base, vec, ver


def load_or_train():
    from sentence_transformers import SentenceTransformer
    if all(os.path.exists(p) for p in (BASE_PATH, VEC_PATH, VER_PATH)):
        st = SentenceTransformer("intfloat/e5-small-v2")
        st.max_seq_length = 512
        with open(BASE_PATH, "rb") as f:
            base = pickle.load(f)
        with open(VEC_PATH, "rb") as f:
            vec = pickle.load(f)
        with open(VER_PATH, "rb") as f:
            ver = pickle.load(f)
        return st, base, vec, ver
    return train_and_save()


def predict(q, a, st, base, vec, ver):
    emb = st.encode(["query: " + q + " passage: " + a], normalize_embeddings=True)
    pb = base.predict_proba(emb)[0]
    pv = ver.predict_proba(vec.transform([q + " [SEP] " + a]))[0]
    pf = W_E5 * pb + (1 - W_E5) * pv
    return pb, pv, pf


def show(q, a, st, base, vec, ver):
    pb, pv, pf = predict(q, a, st, base, vec, ver)
    print("-" * 66)
    print(f"问题：{q}")
    print(f"回答：{a[:200]}{'…' if len(a) > 200 else ''}")
    print(f"基分类器 E5-small+LR ：{ID2LABEL[int(pb.argmax())]:16s} 置信度 {pb.max():.3f}")
    print(f"验证器   TF-IDF+LR   ：{ID2LABEL[int(pv.argmax())]}")
    print(f"双视图融合(w={W_E5:.2f}) ：{ID2LABEL[int(pf.argmax())]:16s} 置信度 {pf.max():.3f}")
    print("类别概率（融合）：" + "  ".join(f"{LABELS[i]}={pf[i]:.3f}" for i in range(3)))
    print("-" * 66)


EXAMPLES = [
    ("Do you support increasing taxes?",
     "We always value the wellbeing of our citizens and will consider all factors comprehensively."),
    ("Will tuition fees go up next year?",
     "The school has always attached great importance to education quality and will take multiple factors into account."),
    ("How many troops will be deployed?",
     "We will announce the details at the appropriate time."),
    ("Is the economy improving?",
     "Yes, the latest report shows GDP grew 2.3 percent last quarter and unemployment fell to 4.1 percent."),
    ("Do you know who leaked the document?", "I don't know anything about that."),
]


def main():
    print("=" * 66)
    print("对话问答回避检测 · 交互式测试")
    print("=" * 66)
    st, base, vec, ver = load_or_train()
    print("标签：Clear Reply / Ambivalent / Clear Non-Reply")
    print("输入英文问题与回答；问题输入 example 查看内置示例；留空退出。\n")
    while True:
        q = input("问题（英文，留空退出）：").strip()
        if not q:
            print("已退出。")
            break
        if q.lower() == "example":
            for i, (eq, ea) in enumerate(EXAMPLES, 1):
                print(f"\n[示例 {i}]")
                show(eq, ea, st, base, vec, ver)
            continue
        a = input("回答（英文）：").strip()
        if not a:
            print("回答为空，跳过。")
            continue
        show(q, a, st, base, vec, ver)


if __name__ == "__main__":
    main()

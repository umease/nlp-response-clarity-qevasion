# -*- coding: utf-8 -*-
"""QEvasion 实验结果检验平台（Streamlit）。

用途：不依赖报告文字，直接从 outputs/ 的预测文件与模型缓存复核论文中的每个数字，
并支持浏览误判样本、输入新问答实时查看 E5、TF-IDF、双视图融合与级联的判定；
载入测试集样本时额外显示 RoBERTa（5 折 / 10 折）、多任务、DeBERTa（Duluth 方案）与三视图 / 最终融合的缓存结果。

运行（在实验代码目录下）：
    streamlit run app.py
"""
import os
import sys
import json
import pickle

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_fscore_support,
                             confusion_matrix)

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from common import (LABELS, LABEL2ID, ID2LABEL, SEED, evaluate, load_qevasion,
                    pair_text)  # noqa: E402

OUT_DIR = os.path.join(ROOT, "outputs")
FIG_DIR = os.path.join(ROOT, "figures")
MODEL_DIR = os.path.join(OUT_DIR, "models")

st.set_page_config(page_title="QEvasion 实验结果检验平台", layout="wide",
                   initial_sidebar_state="expanded")

LABEL_COLORS = {"Clear Reply": "#3A6EA5", "Ambivalent": "#8E1440", "Clear Non-Reply": "#2E7D5B"}


# ===================== 数据读取（缓存） =====================
@st.cache_data(show_spinner=False)
def read_json(name):
    with open(os.path.join(OUT_DIR, name), encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def read_csv(name):
    return pd.read_csv(os.path.join(OUT_DIR, name), encoding="utf-8")


@st.cache_data(show_spinner=False)
def split_frame(split="test"):
    """数据集的全文与元信息（train 3448 条 / test 308 条）；离线缓存不可用时返回 None。"""
    try:
        d = load_qevasion()[split]
        return pd.DataFrame({
            "id": np.arange(d["n"]),
            "question": d["question"],
            "answer": d["answer"],
            "gold": [ID2LABEL[i] for i in d["y"]],
            "url": d["url"],
            "evasion": d["evasion"],
        })
    except Exception:
        return None


def test_frame():
    return split_frame("test")


@st.cache_data(show_spinner=False)
def qevasion_frames():
    d = load_qevasion()
    return d["train"], d["test"]


@st.cache_resource(show_spinner=False)
def load_predictors():
    """加载缓存模型：冻结 E5-small + LR（基分类器）、TF-IDF + LR（验证器）。"""
    from sentence_transformers import SentenceTransformer

    with open(os.path.join(MODEL_DIR, "base_e5_lr.pkl"), "rb") as f:
        base = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "verifier_tfidf_vec.pkl"), "rb") as f:
        vec = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "verifier_tfidf_lr.pkl"), "rb") as f:
        ver = pickle.load(f)
    encoder = SentenceTransformer("intfloat/e5-small-v2")
    encoder.max_seq_length = 512
    return encoder, base, vec, ver


# ===================== 通用工具 =====================
def fmt(x, nd=4):
    return f"{x:.{nd}f}"


def compare_table(reported, recomputed, keys, names, tol=5e-4):
    rows = []
    for k, nm in zip(keys, names):
        a = float(reported[k])
        b = float(recomputed[k])
        diff = b - a
        ok = abs(diff) <= tol
        rows.append({"指标": nm, "报告值": fmt(a), "复核值": fmt(b),
                     "差值": f"{diff:+.4f}", "结论": "一致" if ok else "不一致"})
    return pd.DataFrame(rows)


def cm_heatmap(cm, labels, title):
    cm = np.asarray(cm)
    fig = go.Figure(go.Heatmap(
        z=cm, x=labels, y=labels, text=cm, texttemplate="%{text}",
        colorscale=[[0, "#F5F7FA"], [1, "#8E1440"]], showscale=False,
        hovertemplate="真实 %{y} → 预测 %{x}<br>样本数 %{z}<extra></extra>"))
    fig.update_layout(title=title, height=360, margin=dict(l=10, r=10, t=48, b=10),
                      xaxis_title="预测标签", yaxis_title="真实标签", font=dict(size=12))
    return fig


def prob_bars(probs, labels, title="概率"):
    colors = [LABEL_COLORS.get(l, "#7A7A7A") for l in labels]
    fig = go.Figure(go.Bar(x=probs, y=labels, orientation="h", marker_color=colors,
                           text=[fmt(p, 3) for p in probs], textposition="outside"))
    fig.update_layout(title=title, height=200, margin=dict(l=10, r=40, t=40, b=10),
                      xaxis=dict(range=[0, 1.05]), showlegend=False)
    return fig


def cascade_predict(rule, tau, base_pred, base_proba, ver_pred):
    """与 run_innovation.py 相同的门控与规则，用于实时判定演示。"""
    conf = base_proba.max(axis=1)
    out = base_pred.copy()
    low = conf < tau
    if low.sum() > 0:
        bp, vp = base_pred[low], ver_pred[low]
        new = bp.copy()
        if rule == "majority_rule":
            new[(bp != vp) & ((bp == 1) | (vp == 1))] = 1
        elif rule == "downgrade_only":
            new[((bp == 0) | (bp == 2)) & (vp == 1)] = 1
        elif rule == "upgrade_only":
            new[(bp == 1) & (vp == 0)] = 0
        elif rule == "asym_both":
            new[((bp == 0) | (bp == 2)) & (vp == 1)] = 1
            new[(bp == 1) & (vp == 0)] = 0
        elif rule == "trust_verifier":
            new[bp != vp] = vp[bp != vp]
        out[low] = new
    return out, int(low.sum())


def binary_metrics(df):
    labels = ["not_entailment", "entailment"]
    y = df["gold"].to_numpy()
    p = df["prediction"].to_numpy()
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=labels, average="macro",
                                                    zero_division=0)
    return {"accuracy": float(accuracy_score(y, p)), "macro_precision": float(pr),
            "macro_recall": float(rc), "macro_f1": float(f1)}


def merge_with_frame(df, tf):
    """把预测 CSV 与数据集全文按 id 合并；以数据集中的 gold 与全文为准。"""
    if tf is None:
        for c in ["question", "answer", "url", "evasion"]:
            if c not in df.columns:
                df[c] = ""
        return df, False
    df = df.drop(columns=[c for c in ["question", "answer", "url", "evasion"] if c in df.columns])
    df = df.merge(tf[["id", "question", "answer", "gold", "url", "evasion"]], on="id", how="left")
    df["gold"] = tf.set_index("id").loc[df["id"], "gold"].to_numpy()
    return df, True


# ===================== 页面：总览 =====================
def page_overview():
    st.title("QEvasion 实验结果检验平台")
    st.caption("所有数字来自 outputs/ 下的预测文件与指标 JSON；本平台可逐项复核，不依赖报告中的表格。")

    m = read_json("metrics.json")
    fm = read_json("finetune_metrics.json")
    em = read_json("ensemble_metrics.json")
    tf = read_json("transfer_finetune_metrics.json")
    dm = read_json("duluth_metrics.json")
    f10 = read_json("finetune10_metrics.json")
    mt = read_json("multitask_metrics.json")
    fn = read_json("final_metrics.json")

    rb10 = tf["data_efficiency"]["10%"]["roberta"]["macro_f1_mean"]
    rb100 = tf["data_efficiency"]["100%"]["roberta"]["macro_f1_mean"]
    rb_f1, d_f1 = fm["test"]["macro_f1"], dm["test"]["macro_f1"]
    single_candidates = [(fm["test"], "RoBERTa 5 折"), (f10["test"], "RoBERTa 10 折"),
                         (mt["test"], "RoBERTa 多任务 5 折"), (dm["test"], "DeBERTa 微调")]
    best_single, best_name = max(single_candidates, key=lambda x: x[0]["macro_f1"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("主任务最佳 Macro-F1（最终融合）", fmt(fn["test"]["macro_f1"]),
              help=f"QEvasion 测试集 308 条，Accuracy {fn['test']['accuracy']:.4f}；旧三视图 {em['test']['fusion']['macro_f1']:.4f}，"
                   f"RoBERTa 5 折 {rb_f1:.4f}，10 折 {f10['test']['macro_f1']:.4f}，多任务 {mt['test']['macro_f1']:.4f}，DeBERTa {d_f1:.4f}")
    c2.metric(f"单模型最佳 Macro-F1（{best_name}）", fmt(best_single["macro_f1"]),
              help=f"RoBERTa 5 折 OOF {fm['oof']['macro_f1']:.4f}；10 折 Accuracy {f10['test']['accuracy']:.4f}、OOF {f10['oof']['macro_f1']:.4f}；"
                   f"多任务 Accuracy {mt['test']['accuracy']:.4f}、OOF {mt['oof']['macro_f1']:.4f}；DeBERTa Accuracy {dm['test']['accuracy']:.4f}")
    c3.metric("迁移任务 Macro-F1（QNLI RoBERTa）", fmt(tf["full"]["metrics"]["macro_f1"]),
              help="QNLI 验证集 800 条；冻结 E5 0.6469，TF-IDF 0.5728")
    c4.metric("数据效率：RoBERTa 10% 相对完整训练", f"{rb10 / rb100:.1%}",
              help="0.7468 / 0.8767；TF-IDF 为 93.8%，E5 为 86.6%")

    st.markdown("### 主任务结果（QEvasion 测试集 308 条）")
    e4 = read_json("ensemble4_metrics.json")
    rows = []
    for v, name, note in [
        (m["majority"], "多数类基线（全判 Ambivalent）", "Accuracy 高但少数类 F1 为 0"),
        (m["tfidf_uni_nocw"], "TF-IDF（unigram，无类别权重）", "偏向多数类"),
        (m["tfidf_uni_balanced"], "TF-IDF（unigram，balanced）", "少数类召回提升"),
        (m["tfidf_bigram_balanced"], "TF-IDF（unigram+bigram，balanced）", "最佳 TF-IDF"),
        (m["e5"], "冻结 E5-small + LR", "句向量压缩与截断，少数类召回受限"),
        (fm["test"], "RoBERTa-base 句对微调（5 折集成）", f"OOF Macro-F1 {fm['oof']['macro_f1']:.4f}"),
        (f10["test"], "RoBERTa-base 句对微调（10 折集成）", f"OOF Macro-F1 {f10['oof']['macro_f1']:.4f}，折数集成"),
        (mt["test"], "RoBERTa 多任务（Clarity + Evasion，5 折）", f"双头辅助监督，OOF Macro-F1 {mt['oof']['macro_f1']:.4f}，单模型 Accuracy 最高"),
        (dm["test"], "DeBERTa-v3-base 句对微调（Duluth 方案，5 折集成）",
         f"focal loss + LLRD + 布尔特征，OOF Macro-F1 {dm['oof']['macro_f1']:.4f}"),
        (em["test"]["fusion"], "旧三视图概率融合（0.30/0.20/0.50）", "RoBERTa 5 折 + E5 + TF-IDF"),
        (fn["test"], "最终融合（0.27/0.18/0.45/0.05/0.05）", "最佳总体；较 10 折 RoBERTa +5.36 pt（CI 不含 0）"),
        (e4["test"]["fusion4"], "四视图概率融合（加入 DeBERTa，附加探索）",
         f"OOF {e4['oof']['fusion4']['macro_f1']:.4f} 高于三视图，但测试集较三视图 {e4['test']['delta_vs_fusion3']:+.4f}，未采用"),
    ]:
        rows.append({
            "模型": name, "Accuracy": fmt(v["accuracy"]),
            "Macro-P": fmt(v["macro_precision"]), "Macro-R": fmt(v["macro_recall"]),
            "Macro-F1": fmt(v["macro_f1"]),
            "95% CI": f"[{v['macro_f1_ci95'][0]:.3f}, {v['macro_f1_ci95'][1]:.3f}]",
            "说明": note,
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.markdown("### 本平台能检验什么")
    st.markdown(
        "- **指标复核**：从 `predictions_*.csv` 重新计算 Accuracy、Macro-F1、类别级指标与混淆矩阵，与 `metrics.json`、`finetune_metrics.json`、`finetune10_metrics.json`、`multitask_metrics.json`、`duluth_metrics.json`、`ensemble_metrics.json`、`final_metrics.json`、`transfer_metrics.json`、`transfer_finetune_metrics.json` 逐项对比；还可现场重训 TF-IDF 三个配置与 E5 编码，独立复现报告数字。\n"
        "- **样本浏览**：按真实标签、预测标签、置信度、关键词筛选 308 条测试样本与 3448 条袋外样本（RoBERTa 5 折 / 10 折、多任务、DeBERTa），查看全文与三类概率。\n"
        "- **实时判定**：输入任意英文问题与回答，查看基分类器（E5）、验证器（TF-IDF）、双视图融合与级联的概率和判定；载入测试集样本时同时显示 RoBERTa、DeBERTa、三视图与最终融合的缓存概率。\n"
        "- **图表与迁移**：查看 fig1–fig24（含 10 折验证曲线、最终融合对比与混淆矩阵）、QNLI 迁移（含 RoBERTa 0.8834）与数据效率（含 RoBERTa 列），并从迁移预测文件复核。")

    st.info("若只想快速验证报告可信度：进入“指标复核”，点“重训 TF-IDF 并对比”，约 15 秒即可看到重训结果与报告值的差异。")


# ===================== 页面：指标复核 =====================
def page_verify():
    st.title("指标复核")
    st.write("选择模型后，从对应预测文件重新计算指标，并与报告中的数值逐项对比。bootstrap 置信区间使用与实验相同的随机种子 42、1000 次重采样。")

    m = read_json("metrics.json")
    fm = read_json("finetune_metrics.json")
    dm = read_json("duluth_metrics.json")
    em = read_json("ensemble_metrics.json")
    f10 = read_json("finetune10_metrics.json")
    mt = read_json("multitask_metrics.json")
    fn = read_json("final_metrics.json")
    inn = read_json("innovation_metrics.json")
    w3 = em["weights"]

    options = {
        "多数类基线（全判 Ambivalent）": dict(csv="predictions_e5.csv", reported=m["majority"],
                                              mode="majority", note="由测试集 gold 构造全判 Ambivalent 的预测"),
        "TF-IDF + LR（unigram+bigram，balanced）": dict(csv="predictions_tfidf.csv",
                                                       reported=m["tfidf_bigram_balanced"], mode="csv",
                                                       note="最佳 TF-IDF 配置的逐样本预测"),
        "冻结 E5-small + LR": dict(csv="predictions_e5.csv", reported=m["e5"], mode="csv",
                                   note="基分类器，query/passage 前缀，512 子词"),
        "RoBERTa-base 句对微调（5 折集成）": dict(csv="predictions_roberta.csv", reported=fm["test"],
                                                 mode="csv",
                                                 note=f"测试集概率为 5 折最佳模型概率平均，OOF Macro-F1 {fm['oof']['macro_f1']:.4f}"),
        "RoBERTa-base 句对微调（10 折集成）": dict(csv="predictions_roberta10.csv", reported=f10["test"],
                                                mode="csv",
                                                note=f"10 折分组交叉验证，测试集为 10 折最佳模型概率平均，OOF Macro-F1 {f10['oof']['macro_f1']:.4f}"),
        "RoBERTa 多任务（Clarity + Evasion，5 折）": dict(csv="predictions_multitask.csv", reported=mt["test"],
                                                       mode="csv",
                                                       note=f"Clarity 3 类头 + Evasion 9 类辅助头共享 [CLS]，验证折选择混合权重；OOF Macro-F1 {mt['oof']['macro_f1']:.4f}"),
        "DeBERTa-v3-base 句对微调（Duluth 方案，5 折集成）": dict(csv="predictions_deberta.csv",
                                                              reported=dm["test"], mode="csv",
                                                              note=f"focal loss（γ=2）、LLRD（α=0.9）与 2 个布尔特征；5 折最佳模型概率平均，OOF Macro-F1 {dm['oof']['macro_f1']:.4f}"),
        "旧三视图概率融合（0.30/0.20/0.50）": dict(csv="predictions_fusion3.csv",
                                                reported=em["test"]["fusion"], mode="csv",
                                                note=f"RoBERTa {w3['roberta']:.2f} + E5 {w3['e5']:.2f} + TF-IDF {w3['tfidf']:.2f}，权重由训练集 5 折 OOF 网格搜索选出"),
        "最终融合（0.27/0.18/0.45/0.05/0.05）": dict(csv="predictions_final.csv", reported=fn["test"],
                                                   mode="csv",
                                                   note=f"RoBERTa 5 折 0.27 + E5 0.18 + TF-IDF 0.45 + RoBERTa 10 折 0.05 + DeBERTa 0.05；OOF Macro-F1 {fn['oof']['macro_f1']:.4f}"),
        "四视图概率融合（加入 DeBERTa，附加探索）": dict(csv="predictions_fusion4.csv",
                                                   reported=read_json("ensemble4_metrics.json")["test"]["fusion4"], mode="csv",
                                                   note="RoBERTa + DeBERTa + E5 + TF-IDF，1771 组权重由 OOF 网格搜索选出；OOF 高于三视图但测试集低于三视图，未采用"),
        "双视图概率融合（w=0.25，附加探索）": dict(csv="predictions_fusion.csv",
                                                 reported=inn["test"]["fusion"], mode="csv",
                                                 note="E5 概率 0.25 + TF-IDF 概率 0.75，早期探索"),
        "所选级联规则（trust_verifier，τ=0.5，附加探索）": dict(csv="predictions_innovation.csv",
                                                             reported=inn["test"]["cascade"], mode="csv",
                                                             note="规则与阈值由训练集 5 折分组交叉验证选出，测试集只评估一次"),
    }
    choice = st.selectbox("选择要复核的模型", list(options.keys()))
    cfg = options[choice]
    df = read_csv(cfg["csv"]).copy()
    if cfg["mode"] == "majority":
        df["prediction"] = "Ambivalent"
    st.caption(cfg["note"] + f"；预测文件：`{cfg['csv']}`，共 {len(df)} 条")

    y_true = df["gold"].map(LABEL2ID).to_numpy()
    y_pred = df["prediction"].map(LABEL2ID).to_numpy()
    rec = evaluate(y_true, y_pred, n_boot=1000)

    st.markdown("#### 总体指标对比")
    cmp_df = compare_table(cfg["reported"], rec,
                           ["accuracy", "macro_precision", "macro_recall", "macro_f1"],
                           ["Accuracy", "Macro-Precision", "Macro-Recall", "Macro-F1"])
    st.dataframe(cmp_df, width="stretch", hide_index=True)

    ci_rep = cfg["reported"]["macro_f1_ci95"]
    ci_rec = rec["macro_f1_ci95"]
    st.caption(f"Macro-F1 95% CI：报告 [{ci_rep[0]:.4f}, {ci_rep[1]:.4f}]；复核 [{ci_rec[0]:.4f}, {ci_rec[1]:.4f}]"
               "（bootstrap 重采样的随机数序列相同，理论上应完全一致；差异只来自预测文件的小数位）")

    left, right = st.columns([1, 1])
    with left:
        st.markdown("#### 类别级指标对比")
        pc_rows = []
        for lab in LABELS:
            a = cfg["reported"]["per_class"][lab]
            b = rec["per_class"][lab]
            pc_rows.append({
                "类别": lab, "样本数": a["support"],
                "报告 P": fmt(a["precision"]), "复核 P": fmt(b["precision"]),
                "报告 R": fmt(a["recall"]), "复核 R": fmt(b["recall"]),
                "报告 F1": fmt(a["f1"]), "复核 F1": fmt(b["f1"]),
            })
        st.dataframe(pd.DataFrame(pc_rows), width="stretch", hide_index=True)
    with right:
        st.markdown("#### 混淆矩阵（复核值）")
        st.plotly_chart(cm_heatmap(rec["confusion_matrix"], LABELS, "行：真实标签，列：预测标签"),
                        width="stretch")
        rep_cm = np.asarray(cfg["reported"]["confusion_matrix"])
        st.caption("与报告混淆矩阵逐元素一致" if np.array_equal(rep_cm, np.asarray(rec["confusion_matrix"]))
                   else "与报告混淆矩阵存在差异，请检查")

    st.divider()
    st.markdown("### 独立重训复核（不依赖已保存的预测文件）")
    st.write("以下操作会读取训练集重新训练模型，并在测试集上重新评估，用于验证报告数字不是手工填写。")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("重训 TF-IDF 三个配置并对比（约 15 秒）", width="stretch"):
            with st.spinner("正在重训 TF-IDF（unigram 无权重 / unigram balanced / unigram+bigram balanced）..."):
                tr, te = qevasion_frames()
                from sklearn.feature_extraction.text import TfidfVectorizer
                from sklearn.linear_model import LogisticRegression
                Xtr = pair_text(tr["question"], tr["answer"])
                Xte = pair_text(te["question"], te["answer"])
                rows = []
                for key, name, ngram, cw in [
                    ("tfidf_uni_nocw", "unigram，无类别权重", (1, 1), None),
                    ("tfidf_uni_balanced", "unigram，balanced", (1, 1), "balanced"),
                    ("tfidf_bigram_balanced", "unigram+bigram，balanced", (1, 2), "balanced"),
                ]:
                    vec = TfidfVectorizer(ngram_range=ngram, min_df=2, max_features=50000,
                                          sublinear_tf=True)
                    clf = LogisticRegression(C=1.0, class_weight=cw, max_iter=2000,
                                             random_state=SEED).fit(vec.fit_transform(Xtr), tr["y"])
                    pred = clf.predict(vec.transform(Xte))
                    r = evaluate(te["y"], pred, n_boot=300)
                    rep = m[key]
                    rows.append({"配置": name, "报告 Accuracy": fmt(rep["accuracy"]),
                                 "重训 Accuracy": fmt(r["accuracy"]),
                                 "报告 Macro-F1": fmt(rep["macro_f1"]),
                                 "重训 Macro-F1": fmt(r["macro_f1"]),
                                 "差值": f"{r['macro_f1'] - rep['macro_f1']:+.4f}"})
                st.session_state["tfidf_retrain"] = pd.DataFrame(rows)
            st.success("重训完成")
        if "tfidf_retrain" in st.session_state:
            st.dataframe(st.session_state["tfidf_retrain"], width="stretch", hide_index=True)

    with col2:
        if st.button("重跑 E5 编码并对比（约 30 秒，需模型缓存）", width="stretch"):
            with st.spinner("正在加载 E5-small 并编码训练集与测试集..."):
                try:
                    from sklearn.linear_model import LogisticRegression
                    tr, te = qevasion_frames()
                    encoder, _, _, _ = load_predictors()
                    Etr = encoder.encode(["query: " + q + " passage: " + a
                                          for q, a in zip(tr["question"], tr["answer"])],
                                         normalize_embeddings=True, batch_size=64,
                                         show_progress_bar=False)
                    Ete = encoder.encode(["query: " + q + " passage: " + a
                                          for q, a in zip(te["question"], te["answer"])],
                                         normalize_embeddings=True, batch_size=64,
                                         show_progress_bar=False)
                    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000,
                                             random_state=SEED).fit(Etr, tr["y"])
                    pred = clf.predict(Ete)
                    r = evaluate(te["y"], pred, n_boot=300)
                    rep = m["e5"]
                    st.session_state["e5_retrain"] = pd.DataFrame([{
                        "指标": "Macro-F1", "报告值": fmt(rep["macro_f1"]),
                        "重跑值": fmt(r["macro_f1"]),
                        "差值": f"{r['macro_f1'] - rep['macro_f1']:+.4f}"}])
                except Exception as e:  # 模型缓存缺失或显存不足
                    st.session_state["e5_retrain"] = pd.DataFrame(
                        [{"指标": "错误", "报告值": "—", "重跑值": str(e)[:80], "差值": "—"}])
        if "e5_retrain" in st.session_state:
            st.dataframe(st.session_state["e5_retrain"], width="stretch", hide_index=True)

    st.caption("说明：unigram 两个配置在原实验中只保存了指标、未保存逐样本预测文件，因此其逐样本复核只能通过上面的重训完成；其余模型均有 predictions_*.csv 可直接复核。")

    st.divider()
    st.markdown("### 袋外（OOF）与分组、错误结构复核")
    st.write("以下数字不依赖 JSON，直接从预测文件与数据集元信息重新计算，用于核对报告 4.3 至 4.5 节的 OOF、同源采访分组、错误互补与长度分桶。")

    with st.expander("RoBERTa 5 折袋外预测（训练集 3448 条）", expanded=False):
        if st.button("复核 OOF 指标（约 1 秒）", key="btn_oof"):
            oof = read_csv("predictions_roberta_oof.csv")
            yt = oof["gold"].map(LABEL2ID).to_numpy()
            yp = oof["prediction"].map(LABEL2ID).to_numpy()
            ro = evaluate(yt, yp, n_boot=1000)
            cmp_oof = compare_table(fm["oof"], ro,
                                    ["accuracy", "macro_precision", "macro_recall", "macro_f1"],
                                    ["Accuracy", "Macro-Precision", "Macro-Recall", "Macro-F1"])
            cm_ok = np.array_equal(np.asarray(fm["oof"]["confusion_matrix"]),
                                   np.asarray(ro["confusion_matrix"]))
            txt = (f"Macro-F1 95% CI：报告 [{fm['oof']['macro_f1_ci95'][0]:.4f}, {fm['oof']['macro_f1_ci95'][1]:.4f}]；"
                   f"复核 [{ro['macro_f1_ci95'][0]:.4f}, {ro['macro_f1_ci95'][1]:.4f}]；"
                   f"混淆矩阵{'逐元素一致' if cm_ok else '不一致'}。")
            st.session_state["oof_check"] = (cmp_oof, txt)
        if "oof_check" in st.session_state:
            cmp_oof, txt = st.session_state["oof_check"]
            st.dataframe(cmp_oof, width="stretch", hide_index=True)
            st.caption(txt)

    with st.expander("DeBERTa-v3-base 5 折袋外预测（Duluth 方案，训练集 3448 条）", expanded=False):
        if st.button("复核 DeBERTa OOF 指标（约 1 秒）", key="btn_oof_d"):
            oof = read_csv("predictions_deberta_oof.csv")
            yt = oof["gold"].map(LABEL2ID).to_numpy()
            yp = oof["prediction"].map(LABEL2ID).to_numpy()
            ro = evaluate(yt, yp, n_boot=1000)
            cmp_oof = compare_table(dm["oof"], ro,
                                    ["accuracy", "macro_precision", "macro_recall", "macro_f1"],
                                    ["Accuracy", "Macro-Precision", "Macro-Recall", "Macro-F1"])
            cm_ok = np.array_equal(np.asarray(dm["oof"]["confusion_matrix"]),
                                   np.asarray(ro["confusion_matrix"]))
            txt = (f"Macro-F1 95% CI：报告 [{dm['oof']['macro_f1_ci95'][0]:.4f}, {dm['oof']['macro_f1_ci95'][1]:.4f}]；"
                   f"复核 [{ro['macro_f1_ci95'][0]:.4f}, {ro['macro_f1_ci95'][1]:.4f}]；"
                   f"混淆矩阵{'逐元素一致' if cm_ok else '不一致'}。")
            st.session_state["oof_check_d"] = (cmp_oof, txt)
        if "oof_check_d" in st.session_state:
            cmp_oof, txt = st.session_state["oof_check_d"]
            st.dataframe(cmp_oof, width="stretch", hide_index=True)
            st.caption(txt)

    with st.expander("RoBERTa 10 折袋外预测（训练集 3448 条）", expanded=False):
        if st.button("复核 10 折 OOF 指标（约 1 秒）", key="btn_oof_10"):
            oof = read_csv("predictions_roberta10_oof.csv")
            yt = oof["gold"].map(LABEL2ID).to_numpy()
            yp = oof["prediction"].map(LABEL2ID).to_numpy()
            ro = evaluate(yt, yp, n_boot=1000)
            cmp_oof = compare_table(f10["oof"], ro,
                                    ["accuracy", "macro_precision", "macro_recall", "macro_f1"],
                                    ["Accuracy", "Macro-Precision", "Macro-Recall", "Macro-F1"])
            cm_ok = np.array_equal(np.asarray(f10["oof"]["confusion_matrix"]),
                                   np.asarray(ro["confusion_matrix"]))
            txt = (f"Macro-F1 95% CI：报告 [{f10['oof']['macro_f1_ci95'][0]:.4f}, {f10['oof']['macro_f1_ci95'][1]:.4f}]；"
                   f"复核 [{ro['macro_f1_ci95'][0]:.4f}, {ro['macro_f1_ci95'][1]:.4f}]；"
                   f"混淆矩阵{'逐元素一致' if cm_ok else '不一致'}。")
            st.session_state["oof_check_10"] = (cmp_oof, txt)
        if "oof_check_10" in st.session_state:
            cmp_oof, txt = st.session_state["oof_check_10"]
            st.dataframe(cmp_oof, width="stretch", hide_index=True)
            st.caption(txt)

    with st.expander("RoBERTa 多任务 5 折袋外预测（训练集 3448 条）", expanded=False):
        if st.button("复核多任务 OOF 指标（约 1 秒）", key="btn_oof_mt"):
            oof = read_csv("predictions_multitask_oof.csv")
            yt = oof["gold"].map(LABEL2ID).to_numpy()
            yp = oof["prediction"].map(LABEL2ID).to_numpy()
            ro = evaluate(yt, yp, n_boot=1000)
            cmp_oof = compare_table(mt["oof"], ro,
                                    ["accuracy", "macro_precision", "macro_recall", "macro_f1"],
                                    ["Accuracy", "Macro-Precision", "Macro-Recall", "Macro-F1"])
            cm_ok = np.array_equal(np.asarray(mt["oof"]["confusion_matrix"]),
                                   np.asarray(ro["confusion_matrix"]))
            txt = (f"Macro-F1 95% CI：报告 [{mt['oof']['macro_f1_ci95'][0]:.4f}, {mt['oof']['macro_f1_ci95'][1]:.4f}]；"
                   f"复核 [{ro['macro_f1_ci95'][0]:.4f}, {ro['macro_f1_ci95'][1]:.4f}]；"
                   f"混淆矩阵{'逐元素一致' if cm_ok else '不一致'}。")
            st.session_state["oof_check_mt"] = (cmp_oof, txt)
        if "oof_check_mt" in st.session_state:
            cmp_oof, txt = st.session_state["oof_check_mt"]
            st.dataframe(cmp_oof, width="stretch", hide_index=True)
            st.caption(txt)

    with st.expander("同源采访分组、错误互补与长度分桶（roberta_analysis.json）", expanded=False):
        try:
            tr, te = qevasion_frames()
            ra = read_json("roberta_analysis.json")
            preds = {}
            for tag, csv_name in [("roberta", "predictions_roberta.csv"), ("e5", "predictions_e5.csv"),
                                  ("tfidf", "predictions_tfidf.csv")]:
                d = read_csv(csv_name)
                preds[tag] = d[["prob_Clear Reply", "prob_Ambivalent", "prob_Clear Non-Reply"]].to_numpy(
                    dtype=float).argmax(1)
            train_urls = set(tr["url"])
            overlap = np.array([u in train_urls for u in te["url"]])
            y = te["y"]

            rows = []
            for tag, nm in [("roberta", "RoBERTa"), ("e5", "E5-small"), ("tfidf", "TF-IDF")]:
                for g, gname, mask in [("overlap", "同源采访（118 条）", overlap),
                                       ("disjoint", "不同采访（190 条）", ~overlap)]:
                    rr = evaluate(y[mask], preds[tag][mask], n_boot=500)
                    rep = ra[f"{tag}_{g}"]
                    ok = (abs(rep["macro_f1"] - rr["macro_f1"]) < 5e-4
                          and abs(rep["accuracy"] - rr["accuracy"]) < 5e-4)
                    rows.append({"模型": nm, "分组": gname,
                                 "报告 Acc": fmt(rep["accuracy"]), "复核 Acc": fmt(rr["accuracy"]),
                                 "报告 Macro-F1": fmt(rep["macro_f1"]), "复核 Macro-F1": fmt(rr["macro_f1"]),
                                 "结论": "一致" if ok else "不一致"})
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

            err = {t: preds[t] != y for t in preds}
            e = ra["errors"]
            cm_r = confusion_matrix(y, preds["roberta"], labels=[0, 1, 2])
            cr_amb = int(cm_r[0, 1] + cm_r[1, 0])
            checks = [
                ("RoBERTa 错误数", int(err["roberta"].sum()), e["roberta"]),
                ("E5-small 错误数", int(err["e5"].sum()), e["e5"]),
                ("TF-IDF 错误数", int(err["tfidf"].sum()), e["tfidf"]),
                ("RoBERTa 修正 E5 的条数", int((err["e5"] & ~err["roberta"]).sum()), e["roberta_fixes_e5"]),
                ("E5 修正 RoBERTa 的条数", int((err["roberta"] & ~err["e5"]).sum()), e["e5_fixes_roberta"]),
                ("RoBERTa 修正 TF-IDF 的条数", int((err["tfidf"] & ~err["roberta"]).sum()), e["roberta_fixes_tfidf"]),
                ("TF-IDF 修正 RoBERTa 的条数", int((err["roberta"] & ~err["tfidf"]).sum()), e["tfidf_fixes_roberta"]),
                ("E5 与 TF-IDF 均错、RoBERTa 判对", int((err["e5"] & err["tfidf"] & ~err["roberta"]).sum()),
                 e["roberta_fixes_both"]),
                ("E5 与 TF-IDF 均对、RoBERTa 判错", int((err["roberta"] & ~err["e5"] & ~err["tfidf"]).sum()),
                 e["both_fix_roberta"]),
            ]
            chk_rows = [{"项目": nm, "复核值": str(v), "报告值": str(rep),
                         "结论": "一致" if v == rep else "不一致"} for nm, v, rep in checks]
            chk_rows.append({
                "项目": "Clear Reply 与 Ambivalent 互混（占错误比例）",
                "复核值": f"{cr_amb}（{cr_amb / max(1, int(err['roberta'].sum())):.1%}）",
                "报告值": f"{e['cr_amb_confusion_roberta']}（{e['cr_amb_share_roberta']:.1%}）",
                "结论": "一致" if cr_amb == e["cr_amb_confusion_roberta"] else "不一致"})
            st.dataframe(pd.DataFrame(chk_rows), width="stretch", hide_index=True)

            a_len = np.array([len(str(a).split()) for a in te["answer"]])
            short, long_ = a_len <= 150, a_len > 400
            len_rows = []
            for tag, nm in [("roberta", "RoBERTa"), ("e5", "E5-small"), ("tfidf", "TF-IDF")]:
                s_err, l_err = float(err[tag][short].mean()), float(err[tag][long_].mean())
                rep = ra[f"{tag}_length"]
                ok = abs(rep["short_err"] - s_err) < 5e-4 and abs(rep["long_err"] - l_err) < 5e-4
                len_rows.append({"模型": nm, "≤150 词错误率": f"{s_err:.1%}", "报告值（≤150 词）": f"{rep['short_err']:.1%}",
                                 ">400 词错误率": f"{l_err:.1%}", "报告值（>400 词）": f"{rep['long_err']:.1%}",
                                 "结论": "一致" if ok else "不一致"})
            st.dataframe(pd.DataFrame(len_rows), width="stretch", hide_index=True)

            f3 = read_csv("predictions_fusion3.csv")["prediction"].map(LABEL2ID).to_numpy()
            ef = f3 != y
            st.caption(f"三视图融合复核：错误 {int(ef.sum())} 条；融合修正 RoBERTa {int((err['roberta'] & ~ef).sum())} 条，"
                       f"RoBERTa 修正融合 {int((ef & ~err['roberta']).sum())} 条，两者均错 {int((ef & err['roberta']).sum())} 条；"
                       f"Clear Reply→Ambivalent {int(((y == 0) & (f3 == 1)).sum())} 条、"
                       f"Ambivalent→Clear Reply {int(((y == 1) & (f3 == 0)).sum())} 条。")
        except Exception as exc:
            st.warning(f"分组复核计算失败：{exc}")


# ===================== 页面：样本浏览 =====================
def browse_view(df, key):
    """标签筛选、关键词筛选、列表与单条详情（主任务与 OOF 共用）。"""
    c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.0, 1.6])
    gold_sel = c1.multiselect("真实标签", LABELS, default=LABELS, key=f"f_gold_{key}")
    pred_sel = c2.multiselect("预测标签", LABELS, default=LABELS, key=f"f_pred_{key}")
    only_err = c3.checkbox("只看误判", value=False, key=f"f_err_{key}")
    kw = c4.text_input("关键词（问题或回答包含）", "", key=f"f_kw_{key}")

    mask = df["gold"].isin(gold_sel) & df["prediction"].isin(pred_sel)
    if only_err:
        mask &= df["gold"] != df["prediction"]
    if kw.strip():
        k = kw.strip().lower()
        mask &= (df["question"].astype(str).str.lower().str.contains(k, na=False, regex=False)
                 | df["answer"].astype(str).str.lower().str.contains(k, na=False, regex=False))
    view = df[mask].reset_index(drop=True)
    st.caption(f"筛选结果 {len(view)} 条 / 全部 {len(df)} 条；误判 {int((view['gold'] != view['prediction']).sum())} 条")

    head = view[["id", "gold", "prediction", "confidence", "question"]].copy()
    head["question"] = head["question"].astype(str).str.slice(0, 90) + "…"
    st.dataframe(head, width="stretch", hide_index=True, height=300)

    if len(view):
        ids = view["id"].tolist()
        sel_id = st.selectbox("查看某条样本详情", ids, key=f"samp_id_{key}")
        row = view[view["id"] == sel_id].iloc[0]
        st.markdown(f"**样本 #{int(row['id'])}　真实标签：{row['gold']}　预测：{row['prediction']}　置信度：{row['confidence']:.4f}**")
        st.markdown("**问题 question**")
        st.write(row["question"])
        st.markdown("**回答 interview_answer**")
        st.write(row["answer"])
        probs = [float(row[f"prob_{l}"]) for l in LABELS]
        st.plotly_chart(prob_bars(probs, LABELS, "三类概率"), width="content")
        if "evasion" in row and pd.notna(row.get("evasion")) and str(row.get("evasion")).strip():
            st.caption(f"细粒度回避策略（evasion_label）：{row['evasion']}")


def page_samples():
    st.title("样本浏览")
    tab1, tab2, tab3 = st.tabs(["主任务 QEvasion（测试集 308 条）", "迁移任务 QNLI（验证集 800 条）",
                                "袋外 OOF（训练集 3448 条）"])

    with tab1:
        model_map = {
            "最终融合（五视图，0.27/0.18/0.45/0.05/0.05）": "predictions_final.csv",
            "旧三视图概率融合（0.30/0.20/0.50）": "predictions_fusion3.csv",
            "RoBERTa 多任务（Clarity + Evasion，5 折）": "predictions_multitask.csv",
            "RoBERTa 句对微调（10 折集成）": "predictions_roberta10.csv",
            "RoBERTa 句对微调（5 折集成）": "predictions_roberta.csv",
            "DeBERTa 句对微调（Duluth 方案，5 折集成）": "predictions_deberta.csv",
            "冻结 E5-small + LR": "predictions_e5.csv",
            "TF-IDF + LR": "predictions_tfidf.csv",
            "双视图概率融合（w=0.25，附加探索）": "predictions_fusion.csv",
            "所选级联规则（trust_verifier，τ=0.5，附加探索）": "predictions_innovation.csv",
        }
        mname = st.selectbox("选择模型", list(model_map.keys()), key="samp_model")
        df = read_csv(model_map[mname]).copy()
        tf = test_frame()
        df, ok = merge_with_frame(df, tf)
        if not ok:
            st.warning("未能从离线缓存读取 QEvasion 全文，问题与回答显示为 CSV 中的前 120 字符。")
        browse_view(df, "test")

    with tab2:
        tmap = {
            "RoBERTa 句对微调": "predictions_transfer_roberta.csv",
            "直接迁移（源域词表）": "predictions_transfer_direct.csv",
            "适配后训练（目标域词表）": "predictions_transfer_adapted.csv",
            "冻结 E5-small + LR": "predictions_transfer_e5.csv",
        }
        tname = st.selectbox("选择迁移模型", list(tmap.keys()), key="tsamp_model")
        tdf = read_csv(tmap[tname]).copy()
        tdf["correct"] = tdf["gold"] == tdf["prediction"]
        st.caption(f"共 {len(tdf)} 条，正确 {int(tdf['correct'].sum())} 条，错误 {int((~tdf['correct']).sum())} 条")
        st.dataframe(tdf[["id", "gold", "prediction", "confidence", "prob_not_entailment", "prob_entailment"]],
                     width="stretch", hide_index=True, height=300)
        st.caption("QNLI 预测文件只保存 id、gold、prediction、confidence 与两类概率；文本可通过 run_transfer.py 中的抽样方式（种子 42 抽 4000 条训练、种子 43 抽 800 条验证）从 nyu-mll/glue 的 qnli 子集还原。")

    with tab3:
        oof_map = {
            "RoBERTa 多任务（Clarity + Evasion，5 折）": ("predictions_multitask_oof.csv",
                                                       read_json("multitask_metrics.json")["oof"]["macro_f1"]),
            "RoBERTa 句对微调（10 折集成）": ("predictions_roberta10_oof.csv",
                                            read_json("finetune10_metrics.json")["oof"]["macro_f1"]),
            "DeBERTa 句对微调（Duluth 方案，5 折集成）": ("predictions_deberta_oof.csv",
                                                      read_json("duluth_metrics.json")["oof"]["macro_f1"]),
            "RoBERTa 句对微调（5 折集成）": ("predictions_roberta_oof.csv",
                                            read_json("finetune_metrics.json")["oof"]["macro_f1"]),
        }
        oname = st.selectbox("选择袋外模型", list(oof_map.keys()), key="oof_model")
        ocsv, of1 = oof_map[oname]
        oof = read_csv(ocsv).copy()
        tf_tr = split_frame("train")
        oof, ok = merge_with_frame(oof, tf_tr)
        if not ok:
            st.warning("未能从离线缓存读取训练集全文，问题与回答显示为空。")
        st.caption(f"袋外（out-of-fold）预测：5 折中每条样本均由未见过它的那一折模型判定，共 {len(oof)} 条；与指标 JSON 的 oof 对应（Macro-F1 {of1:.4f}）。")
        browse_view(oof, "oof")


# ===================== 页面：实时判定 =====================
def page_predict():
    st.title("实时判定")
    st.write("输入英文问题与回答，查看基分类器（冻结 E5-small + LR）、验证器（TF-IDF + LR）、双视图融合与级联的判定；"
             "从测试集载入样本时，还会显示 RoBERTa、DeBERTa（Duluth 方案）五折模型与三视图融合的缓存结果。模型读取 outputs/ 的缓存，不重新训练。")

    tf = test_frame()
    options = ["手动输入"]
    if tf is not None:
        options += [f"#{i}｜gold={tf.loc[i, 'gold']}" for i in tf.index]

    sel = st.selectbox("从测试集载入一条样本（可选）", options, key="pick_sample")
    gold = None
    if tf is not None and sel != "手动输入":
        idx = int(sel.split("｜")[0].strip("#"))
        gold = str(tf.loc[idx, "gold"])
        if st.session_state.get("_loaded_sample") != idx:
            st.session_state["q_in"] = tf.loc[idx, "question"]
            st.session_state["a_in"] = tf.loc[idx, "answer"]
            st.session_state["_loaded_sample"] = idx
        st.info(f"样本 #{idx} 的真实标签（gold，来自 QEvasion 官方测试集）：**{gold}**。"
                "问题与回答已自动填入下方文本框，点击“运行判定”后各模型预测会标注是否与 gold 一致。")
    if sel == "手动输入":
        st.session_state["_loaded_sample"] = None

    q = st.text_area("问题 question", key="q_in", height=90,
                     placeholder="例如：Are you willing to acknowledge that a change may be needed?")
    a = st.text_area("回答 interview_answer", key="a_in", height=220,
                     placeholder="粘贴一段英文回答，长度不限；E5 会截断到 512 子词。")

    run = st.button("运行判定", type="primary")
    if run and q.strip() and a.strip():
        with st.spinner("正在加载模型并计算概率（首次加载约 10 秒）..."):
            try:
                encoder, base, vec, ver = load_predictors()
                e5 = encoder.encode(["query: " + q.strip() + " passage: " + a.strip()],
                                    normalize_embeddings=True, show_progress_bar=False)
                pb = base.predict_proba(e5)[0]
                pv = ver.predict_proba(vec.transform(pair_text([q.strip()], [a.strip()])))[0]
                inn = read_json("innovation_metrics.json")
                w = float(inn["oof"]["fusion_selected"]["w_e5"])
                pf = w * pb + (1 - w) * pv
                rule = inn["oof"]["selected"]["rule"]
                tau = float(inn["oof"]["selected"]["tau"])
                base_pred = np.array([int(np.argmax(pb))])
                ver_pred = np.array([int(np.argmax(pv))])
                casc, n_low = cascade_predict(rule, tau, base_pred, pb.reshape(1, -1), ver_pred)

                # 测试集样本：读取 RoBERTa、DeBERTa 五折缓存的概率，计算三视图融合
                rob, rob_label, deb, deb_label, pf3, fuse3_label, w3 = None, None, None, None, None, None, None
                fprobs, flabel = None, None
                sample_idx = st.session_state.get("_loaded_sample")
                if sample_idx is not None:
                    rdf = read_csv("predictions_roberta.csv")
                    rrow = rdf[rdf["id"] == sample_idx]
                    if len(rrow):
                        rob = np.array([float(rrow.iloc[0][f"prob_{l}"]) for l in LABELS])
                        rob_label = str(rrow.iloc[0]["prediction"])
                        w3 = read_json("ensemble_metrics.json")["weights"]
                        pf3 = w3["roberta"] * rob + w3["e5"] * pb + w3["tfidf"] * pv
                        fuse3_label = ID2LABEL[int(np.argmax(pf3))]
                    ddf = read_csv("predictions_deberta.csv")
                    drow = ddf[ddf["id"] == sample_idx]
                    if len(drow):
                        deb = np.array([float(drow.iloc[0][f"prob_{l}"]) for l in LABELS])
                        deb_label = str(drow.iloc[0]["prediction"])
                    fdf = read_csv("predictions_final.csv")
                    frow = fdf[fdf["id"] == sample_idx]
                    if len(frow):
                        fprobs = np.array([float(frow.iloc[0][f"prob_{l}"]) for l in LABELS])
                        flabel = str(frow.iloc[0]["prediction"])

                st.session_state["pred_result"] = dict(
                    pb=pb, pv=pv, pf=pf, base=ID2LABEL[int(base_pred[0])],
                    ver=ID2LABEL[int(ver_pred[0])], fuse=ID2LABEL[int(np.argmax(pf))],
                    casc=ID2LABEL[int(casc[0])], rule=rule, tau=tau, n_low=int(n_low), w=w,
                    rob=rob, rob_label=rob_label, deb=deb, deb_label=deb_label,
                    pf3=pf3, fuse3=fuse3_label, w3=w3, fn=fprobs, fn_label=flabel,
                    idx=sample_idx, gold=gold)
            except Exception as e:
                st.error(f"模型加载或推理失败：{e}")

    if "pred_result" in st.session_state:
        r = st.session_state["pred_result"]
        st.divider()
        g = r.get("gold")
        if g:
            st.markdown(f"#### 真实标签（gold）：{g}" + (f"　（样本 #{int(r['idx'])}）" if r.get("idx") is not None else ""))
        else:
            st.caption("手动输入没有标准答案（gold），以下只显示各模型预测；若想对照 gold，请在上方选择一条测试集样本。")
        c1, c2, c3 = st.columns(3)
        for col, title, pred, probs, note in [
            (c1, "基分类器（冻结 E5-small + LR）", r["base"], r["pb"], "query/passage 前缀，512 子词"),
            (c2, "验证器（TF-IDF + LR）", r["ver"], r["pv"], "unigram+bigram，balanced"),
            (c3, "双视图概率融合（附加探索）", r["fuse"], r["pf"], f"E5 权重 w={r['w']:.2f}"),
        ]:
            with col:
                st.markdown(f"**{title}**")
                st.metric("预测", pred, help=note)
                if g:
                    st.caption("✓ 与 gold 一致" if pred == g else f"✗ 与 gold 不一致（gold 为 {g}）")
                st.plotly_chart(prob_bars([float(x) for x in probs], LABELS, "三类概率"),
                                width="stretch")
        casc_mark = "" if not g else ("，✓ 与 gold 一致" if r["casc"] == g else f"，✗ 与 gold 不一致（gold 为 {g}）")
        st.markdown(f"**所选级联规则**：规则 `{r['rule']}`，阈值 τ={r['tau']:.2f}；"
                    f"基分类器置信度低于 τ 才进入验证，本次该样本{'进入' if r['n_low'] else '未进入'}验证，"
                    f"级联判定为 **{r['casc']}**{casc_mark}。")
        st.caption("级联规则与阈值来自训练集 5 折分组交叉验证（按采访 url 分组），测试集只评估一次；规则为 trust_verifier 时，低置信样本直接采用验证器判定。")

        if r.get("rob") is not None or r.get("deb") is not None or r.get("fn") is not None:
            st.markdown("#### 句对微调模型、三视图与最终融合（测试集缓存概率）")
            d1, d2, d3, d4 = st.columns(4)
            with d1:
                st.markdown(f"**RoBERTa-base 句对微调（5 折集成）**　样本 #{int(r['idx'])}")
                if r.get("rob") is not None:
                    st.metric("预测", r["rob_label"], help="概率取自 predictions_roberta.csv（5 折最佳模型概率平均）")
                    if g:
                        st.caption("✓ 与 gold 一致" if r["rob_label"] == g else f"✗ 与 gold 不一致（gold 为 {g}）")
                    st.plotly_chart(prob_bars([float(x) for x in r["rob"]], LABELS, "RoBERTa 三类概率"),
                                    width="stretch")
                else:
                    st.caption("该样本无 RoBERTa 缓存概率。")
            with d2:
                st.markdown("**DeBERTa-v3-base 句对微调（Duluth 方案）**")
                if r.get("deb") is not None:
                    st.metric("预测", r["deb_label"], help="概率取自 predictions_deberta.csv（5 折最佳模型概率平均；focal loss + LLRD + 布尔特征）")
                    if g:
                        st.caption("✓ 与 gold 一致" if r["deb_label"] == g else f"✗ 与 gold 不一致（gold 为 {g}）")
                    st.plotly_chart(prob_bars([float(x) for x in r["deb"]], LABELS, "DeBERTa 三类概率"),
                                    width="stretch")
                else:
                    st.caption("该样本无 DeBERTa 缓存概率。")
            with d3:
                st.markdown("**旧三视图融合（0.30/0.20/0.50）**")
                if r.get("pf3") is not None:
                    st.metric("预测", r["fuse3"], help="0.30 × RoBERTa + 0.20 × E5 + 0.50 × TF-IDF")
                    if g:
                        st.caption("✓ 与 gold 一致" if r["fuse3"] == g else f"✗ 与 gold 不一致（gold 为 {g}）")
                    st.plotly_chart(prob_bars([float(x) for x in r["pf3"]], LABELS, "旧三视图三类概率"),
                                    width="stretch")
                else:
                    st.caption("该样本无三视图融合缓存概率。")
            with d4:
                st.markdown("**最终融合（五视图）**")
                if r.get("fn") is not None:
                    st.metric("预测", r["fn_label"], help="0.27 × RoBERTa5 + 0.18 × E5 + 0.45 × TF-IDF + 0.05 × RoBERTa10 + 0.05 × DeBERTa")
                    if g:
                        st.caption("✓ 与 gold 一致" if r["fn_label"] == g else f"✗ 与 gold 不一致（gold 为 {g}）")
                    st.plotly_chart(prob_bars([float(x) for x in r["fn"]], LABELS, "最终融合三类概率"),
                                    width="stretch")
                else:
                    st.caption("该样本无最终融合缓存概率。")
            st.caption("旧三视图 = 0.30 × RoBERTa 5 折 + 0.20 × E5 + 0.50 × TF-IDF；最终融合 = 0.27 × RoBERTa 5 折 + 0.18 × E5 + "
                       "0.45 × TF-IDF + 0.05 × RoBERTa 10 折 + 0.05 × DeBERTa。概率取自测试集预测文件，仅对 308 条测试样本提供。")
        else:
            st.caption("句对微调检查点未随代码缓存（RoBERTa 约 2.5 GB、DeBERTa 约 0.7 GB），手动输入只计算 E5、TF-IDF、双视图融合与级联；"
                       "RoBERTa（5 折 / 10 折）、多任务、DeBERTa、三视图与最终融合的判定可在“样本浏览”或上方“从测试集载入一条样本”中查看。")


# ===================== 页面：图表查看 =====================
FIG_INFO = [
    ("fig1_label_distribution.png", "图 1  清晰度标签分布（左：训练集；右：测试集）",
     "训练集 Ambivalent 2040 条、Clear Reply 1052 条、Clear Non-Reply 356 条；测试集为 206、79、23 条。测试集 Ambivalent 占比更高，少数类仅 23 条。"),
    ("fig2_length_distribution.png", "图 2  回答长度分布（左：直方图；右：按标签箱线图）",
     "回答长度右偏，均值 293.57 词高于中位数 207 词；三类长度中位数接近，长度本身不足以区分清晰度。"),
    ("fig3_evasion_distribution.png", "图 3  细粒度回避策略分布（训练集 evasion_label）",
     "Explicit 最多，其次为 Dodging、Implicit、General 与 Deflection；细粒度分布解释了粗粒度边界为何模糊。"),
    ("fig4_source_leakage.png", "图 4  训练集总统分布与测试集同源采访重叠",
     "训练集 Trump 1325、Obama 1010、Bush 714、Biden 399；测试集 118/308（38.31%）的采访 url 出现在训练集。重叠组并不更容易：RoBERTa 在重叠组 Macro-F1 0.4781、非重叠组 0.6691，未见同源采访导致的分数虚高。"),
    ("fig5_tfidf_confusion.png", "图 5  TF-IDF + LR 混淆矩阵（测试集 308 条）",
     "Clear Reply 79 条中判对 25 条、48 条判为 Ambivalent；Ambivalent 206 条中 66 条判为 Clear Reply。"),
    ("fig6_e5_confusion.png", "图 6  冻结 E5-small + LR 混淆矩阵（测试集 308 条）",
     "Clear Reply 判对 26 条、44 条判为 Ambivalent；Ambivalent 中 51 条判为 Clear Reply，错误结构与 TF-IDF 一致。"),
    ("fig7_data_efficiency.png", "图 7  QNLI 数据效率扩展（5 个随机种子，误差棒为标准差）",
     "10% 标注下 TF-IDF 达完整训练的 93.8%，E5 为 86.6%，RoBERTa 为 85.2%；RoBERTa 仅用 10%（400 条）的 0.7468 已高于 E5 全量（4000 条）的 0.6469。"),
    ("fig8_transfer_compare.png", "图 8  QNLI 迁移设置对比（验证集 800 条）",
     "多数类基线 0.3367，直接迁移 0.5459，适配训练 0.5728，冻结 E5 0.6469，RoBERTa 句对微调 0.8834。"),
    ("fig9_innovation_dev.png", "图 9  袋外选择过程（上：硬规则级联随阈值；下：双视图融合权重）",
     "规则与阈值、融合权重均在训练集 5 折分组交叉验证上选择，测试集只评估一次。"),
    ("fig10_innovation_test.png", "图 10  测试集对比（附加探索四种方法）",
     "基分类器 0.4537、验证器 0.4486、级联 0.4400、双视图融合 0.4595；级联下降 1.37 个百分点，双视图融合上升 0.58 个百分点，均不显著。"),
    ("fig11_roberta_dev_curve.png", "图 11  RoBERTa 五折微调：各折验证集 Macro-F1 随轮数变化",
     "五折平均验证 Macro-F1 由第 1 轮 0.3971 升至第 3 轮 0.5900，之后在 0.583 至 0.592 之间波动；各折按验证集 Macro-F1 选最佳轮次（5/5/3/4/3），测试集取 5 折概率平均。"),
    ("fig12_roberta_confusion.png", "图 12  RoBERTa 句对微调（5 折集成）混淆矩阵（测试集 308 条）",
     "Clear Reply 79 条判对 40 条；Ambivalent 206 条判对 149 条；Clear Non-Reply 23 条判对 17 条（召回 0.7391，E5 为 0.5217）。主要错误仍是 Clear Reply 与 Ambivalent 互混（72 条，占错误 70.6%）。"),
    ("fig13_model_compare.png", "图 13  基线模型与 RoBERTa 句对微调对比（测试集 308 条）",
     "多数类 0.2672、TF-IDF unigram 无权重 0.3893、unigram balanced 0.4147、unigram+bigram balanced 0.4486、E5 0.4537、RoBERTa 0.5984；句对微调较最佳冻结表示提升 14.5 个百分点。"),
    ("fig14_ensemble_test.png", "图 14  单模型与三视图概率融合对比（测试集 308 条）",
     "TF-IDF 0.4486、E5 0.4537、RoBERTa 0.5984、三视图融合 0.6468；融合较 RoBERTa 提升 4.84 个百分点（95% CI [-0.26, +9.77]），Acc 0.7240。"),
]


def _duluth_fig_info():
    """图 15 至图 18 的说明由 duluth_metrics.json 动态生成，避免写死数字。"""
    try:
        dm = read_json("duluth_metrics.json")
        fm = read_json("finetune_metrics.json")
        em = read_json("ensemble_metrics.json")
        m = read_json("metrics.json")
    except Exception:
        return []
    folds = dm["folds"]
    best_eps = "、".join(str(f["best_epoch"]) for f in folds)
    first = np.mean([f["epochs"][0]["dev_macro_f1"] for f in folds])
    bests = np.mean([f["best_dev_macro_f1"] for f in folds])
    t = dm["test"]
    pc = t["per_class"]
    cm = np.asarray(t["confusion_matrix"])
    err = int(cm.sum() - np.trace(cm))
    cr_amb = int(cm[0, 1] + cm[1, 0])
    pf = dm["per_fold_test_summary"]
    return [
        ("fig15_deberta_dev_curve.png", "图 15  DeBERTa-v3-base 五折微调：各折留出折 Macro-F1 随轮数变化",
         f"各折按留出折 Macro-F1 选最佳轮次（{'、'.join(str(f['best_epoch']) for f in folds)}）；第 1 轮平均 {first:.4f}，最佳轮平均 {bests:.4f}；单折测试 Macro-F1 为 {pf['macro_f1_mean']:.4f}±{pf['macro_f1_std']:.4f}，五折概率平均为 {t['macro_f1']:.4f}。"),
        ("fig16_deberta_confusion.png", "图 16  DeBERTa-v3-base 句对微调（5 折集成）混淆矩阵（测试集 308 条）",
         f"三类召回率为 Clear Reply {pc['Clear Reply']['recall']:.4f}、Ambivalent {pc['Ambivalent']['recall']:.4f}、Clear Non-Reply {pc['Clear Non-Reply']['recall']:.4f}；"
         f"共错 {err} 条，其中 Clear Reply 与 Ambivalent 互混 {cr_amb} 条（占错误 {cr_amb / max(1, err):.1%}）。"),
        ("fig17_model_compare_all.png", "图 17  五个模型测试集 Macro-F1 对比（含 95% CI）",
         f"TF-IDF {m['tfidf_bigram_balanced']['macro_f1']:.4f}、冻结 E5 {m['e5']['macro_f1']:.4f}、"
         f"RoBERTa {fm['test']['macro_f1']:.4f}、DeBERTa（Duluth 方案）{t['macro_f1']:.4f}、"
         f"三视图融合 {em['test']['fusion']['macro_f1']:.4f}；柱内数字为 Accuracy。"),
        ("fig18_deberta_class_f1.png", "图 18  RoBERTa、DeBERTa（Duluth 方案）与三视图融合的类别 F1 对比",
         f"Clear Reply：RoBERTa {fm['test']['per_class']['Clear Reply']['f1']:.4f}、DeBERTa {pc['Clear Reply']['f1']:.4f}、融合 {em['test']['fusion']['per_class']['Clear Reply']['f1']:.4f}；"
         f"Ambivalent：{fm['test']['per_class']['Ambivalent']['f1']:.4f}、{pc['Ambivalent']['f1']:.4f}、{em['test']['fusion']['per_class']['Ambivalent']['f1']:.4f}；"
         f"Clear Non-Reply：{fm['test']['per_class']['Clear Non-Reply']['f1']:.4f}、{pc['Clear Non-Reply']['f1']:.4f}、{em['test']['fusion']['per_class']['Clear Non-Reply']['f1']:.4f}。"),
        ("fig19_fusion4_test.png", "图 19  加入 DeBERTa 的四视图融合与其余模型在测试集上的对比",
         _e4_note()),
    ]


def _e4_note():
    try:
        e4 = read_json("ensemble4_metrics.json")
        w = e4["weights"]
        return (f"四视图权重 RoBERTa {w['roberta']:.2f}、DeBERTa {w['deberta']:.2f}、E5 {w['e5']:.2f}、TF-IDF {w['tfidf']:.2f}；"
                f"OOF Macro-F1 {e4['oof']['fusion4']['macro_f1']:.4f}（三视图 {e4['oof']['fusion3']['macro_f1']:.4f}），"
                f"测试集 Acc {e4['test']['fusion4']['accuracy']:.4f}、Macro-F1 {e4['test']['fusion4']['macro_f1']:.4f}，"
                f"较三视图 {e4['test']['delta_vs_fusion3']:+.4f}（95% CI [{e4['test']['delta_vs_fusion3_ci95'][0]:+.4f}, {e4['test']['delta_vs_fusion3_ci95'][1]:+.4f}]）；"
                "袋外增益未转化为测试集增益，未采用。")
    except Exception:
        return "四视图融合（RoBERTa+DeBERTa+E5+TF-IDF）的测试集对比。"


def _final_fig_info():
    """图 20 至图 24 的说明由最终指标 JSON 动态生成。"""
    try:
        f10 = read_json("finetune10_metrics.json")
        fn = read_json("final_metrics.json")
        mt = read_json("multitask_metrics.json")
        em = read_json("ensemble_metrics.json")
    except Exception:
        return []
    t = fn["test"]
    d10 = fn["delta_vs_roberta10"]
    d10c = fn["delta_vs_roberta10_ci95"]
    dold = fn["delta_vs_old_fusion3"]
    doldc = fn["delta_vs_old_ci95"]
    return [
        ("fig20_roberta10_dev_curve.png", "图 20  RoBERTa-base 10 折微调：各折留出折 Macro-F1 随轮数变化",
         f"各折最佳轮次为 {'、'.join(str(f['best_epoch']) for f in f10['folds'])}；单折测试 Macro-F1 均值 {f10['per_fold_test_summary']['macro_f1_mean']:.4f}±{f10['per_fold_test_summary']['macro_f1_std']:.4f}，10 折概率平均的 OOF Macro-F1 为 {f10['oof']['macro_f1']:.4f}、测试集 {f10['test']['macro_f1']:.4f}。"),
        ("fig21_roberta10_confusion.png", "图 21  RoBERTa-base 句对微调（10 折集成）混淆矩阵（测试集 308 条）",
         f"测试集 Accuracy {f10['test']['accuracy']:.4f}、Macro-F1 {f10['test']['macro_f1']:.4f}；三类 F1：Clear Reply {f10['test']['per_class']['Clear Reply']['f1']:.4f}、Ambivalent {f10['test']['per_class']['Ambivalent']['f1']:.4f}、Clear Non-Reply {f10['test']['per_class']['Clear Non-Reply']['f1']:.4f}。"),
        ("fig22_roberta10_compare.png", "图 22  5 折与 10 折 RoBERTa、多任务模型的测试集对比",
         f"RoBERTa 5 折 {read_json('finetune_metrics.json')['test']['macro_f1']:.4f}、10 折 {f10['test']['macro_f1']:.4f}、多任务 5 折 {mt['test']['macro_f1']:.4f}；10 折相对 5 折 OOF 提升 {f10['oof']['macro_f1'] - read_json('finetune_metrics.json')['oof']['macro_f1']:+.4f}。"),
        ("fig23_final_compare.png", "图 23  各模型在 QEvasion 测试集上的 Accuracy 与 Macro-F1",
         f"最终融合 Accuracy {t['accuracy']:.4f}、Macro-F1 {t['macro_f1']:.4f}（95% CI [{t['macro_f1_ci95'][0]:.3f}, {t['macro_f1_ci95'][1]:.3f}]）；较旧三视图 {em['test']['fusion']['macro_f1']:.4f} 提升 {dold:+.4f}（CI [{doldc[0]:+.3f}, {doldc[1]:+.3f}]），较 10 折 RoBERTa 提升 {d10:+.4f}（CI [{d10c[0]:+.3f}, {d10c[1]:+.3f}]）。"),
        ("fig24_final_confusion.png", "图 24  最终融合混淆矩阵（测试集 308 条）",
         f"三类召回率：Clear Reply {t['per_class']['Clear Reply']['recall']:.4f}、Ambivalent {t['per_class']['Ambivalent']['recall']:.4f}、Clear Non-Reply {t['per_class']['Clear Non-Reply']['recall']:.4f}；错误仍集中在 Ambivalent 与 Clear Reply 之间。"),
    ]


def page_figures():
    st.title("图表查看")
    info = FIG_INFO + _duluth_fig_info() + _final_fig_info()
    names = [x[1] for x in info]
    sel = st.selectbox("选择图表", names)
    fn, cap, note = next(x for x in info if x[1] == sel)
    path = os.path.join(FIG_DIR, fn)
    if os.path.exists(path):
        st.image(path, caption=cap, width="stretch")
    else:
        st.warning(f"未找到 {fn}，请先运行 run_experiment.py / run_transfer.py / run_innovation.py / run_finetune.py / run_ensemble.py / run_duluth.py / plot_duluth_compare.py 生成图表。")
    st.markdown(f"**读图要点**：{note}")
    st.caption("图表由脚本直接生成，数据源与“指标复核”页一致；图片文件位于 figures/。")


# ===================== 页面：迁移与数据效率 =====================
def page_transfer():
    st.title("迁移与数据效率")
    t = read_json("transfer_metrics.json")
    ft = read_json("transfer_finetune_metrics.json")
    st.markdown("### QNLI 迁移结果（验证集 800 条）")
    rows = []
    for v, name in [(t["majority"], "多数类基线（全判 entailment）"),
                    (t["direct_transfer"], "直接迁移（源域词表）"),
                    (t["adapted_train"], "适配后训练（目标域词表）"),
                    (t["e5_transfer"], "冻结 E5-small + LR"),
                    (ft["full"]["metrics"], "RoBERTa-base 句对微调")]:
        rows.append({"设置": name, "Accuracy": fmt(v["accuracy"]), "Macro-F1": fmt(v["macro_f1"]),
                     "95% CI": f"[{v['macro_f1_ci95'][0]:.3f}, {v['macro_f1_ci95'][1]:.3f}]"})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption("RoBERTa 行：训练集 4000 条、3 轮（约 63 秒）；数据效率实验使用 5 个随机种子（42–46），均值见下表。")

    st.markdown("#### 从迁移预测文件复核")
    map_ = {"直接迁移": ("predictions_transfer_direct.csv", t["direct_transfer"]),
            "适配后训练": ("predictions_transfer_adapted.csv", t["adapted_train"]),
            "冻结 E5-small + LR": ("predictions_transfer_e5.csv", t["e5_transfer"]),
            "RoBERTa 句对微调": ("predictions_transfer_roberta.csv", ft["full"]["metrics"])}
    sel = st.selectbox("选择迁移模型复核", list(map_.keys()), key="tv_sel")
    csv_name, rep = map_[sel]
    df = read_csv(csv_name)
    rec = binary_metrics(df)
    cmp_df = compare_table(rep, rec, ["accuracy", "macro_precision", "macro_recall", "macro_f1"],
                           ["Accuracy", "Macro-Precision", "Macro-Recall", "Macro-F1"])
    st.dataframe(cmp_df, width="stretch", hide_index=True)

    # 多数类基线：用任一预测文件的 gold 构造全判 entailment
    df_maj = df.copy()
    df_maj["prediction"] = "entailment"
    rec_maj = binary_metrics(df_maj)
    st.caption(f"多数类基线复核：Accuracy {fmt(rec_maj['accuracy'])}，Macro-F1 {fmt(rec_maj['macro_f1'])}；"
               f"报告值 {fmt(t['majority']['accuracy'])} / {fmt(t['majority']['macro_f1'])}")

    st.divider()
    st.markdown("### 数据效率扩展（QNLI，5 个随机种子）")
    full = {"tfidf": t["data_efficiency"]["100%"]["tfidf"]["macro_f1_mean"],
            "e5": t["data_efficiency"]["100%"]["e5"]["macro_f1_mean"],
            "roberta": ft["data_efficiency"]["100%"]["roberta"]["macro_f1_mean"]}

    def mean_std(k, frac):
        src = t["data_efficiency"][frac][k] if k != "roberta" else ft["data_efficiency"][frac]["roberta"]
        return f"{src['macro_f1_mean']:.4f} ± {src['macro_f1_std']:.4f}", src["macro_f1_mean"]

    rows = []
    for frac in ["10%", "30%", "100%"]:
        d = t["data_efficiency"][frac]
        tf_txt, tf_m = mean_std("tfidf", frac)
        e5_txt, e5_m = mean_std("e5", frac)
        rb_txt, rb_m = mean_std("roberta", frac)
        rows.append({
            "训练比例": frac, "样本数": d["n_train"],
            "TF-IDF Macro-F1": tf_txt, "E5 Macro-F1": e5_txt, "RoBERTa Macro-F1": rb_txt,
            "RoBERTa 相对完整训练": f"{rb_m / full['roberta']:.1%}",
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption("相对完整训练（100%）：TF-IDF "
               + " / ".join(f"{t['data_efficiency'][f]['tfidf']['macro_f1_mean'] / full['tfidf']:.1%}" for f in ["10%", "30%", "100%"])
               + "；E5 "
               + " / ".join(f"{t['data_efficiency'][f]['e5']['macro_f1_mean'] / full['e5']:.1%}" for f in ["10%", "30%", "100%"])
               + "；RoBERTa "
               + " / ".join(f"{ft['data_efficiency'][f]['roberta']['macro_f1_mean'] / full['roberta']:.1%}" for f in ["10%", "30%", "100%"])
               + "。")
    fig7 = os.path.join(FIG_DIR, "fig7_data_efficiency.png")
    if os.path.exists(fig7):
        st.image(fig7, caption="图 7  QNLI 数据效率扩展（误差棒为标准差）", width=640)


# ===================== 页面：使用说明 =====================
def page_about():
    st.title("使用说明与复核口径")
    st.markdown(
        "**平台位置**：`01_实验代码/app.py`，读取同目录的 `outputs/` 与 `figures/`，不修改任何实验结果文件。\n\n"
        "**启动方式**\n"
        "```bash\ncd 01_实验代码\nstreamlit run app.py\n```\n"
        "浏览器会自动打开 `http://localhost:8501`；关闭终端或按 Ctrl+C 结束。\n\n"
        "**依赖**：streamlit、plotly、pandas、scikit-learn、sentence-transformers、torch（均已在 Anaconda 环境安装）。\n\n"
        "**复核口径**\n"
        "1. 主任务：Macro-F1 为三类 F1 的等权平均；bootstrap 95% CI 使用 1000 次重采样、种子 42。\n"
        "2. 类别级指标：sklearn `precision_recall_fscore_support`，零除记 0。\n"
        "3. RoBERTa：训练集 5 折分组交叉验证（按采访 url 分组），每折按验证集 Macro-F1 选最佳轮次；OOF 为 3448 条袋外预测，测试集为 5 折最佳模型概率的平均。\n"
        "4. DeBERTa（Duluth 方案）：microsoft/deberta-v3-base 句对微调，focal loss（γ=2）、LLRD（α=0.9）、2 个布尔特征（是否含肯定式疑问句、是否含多个问号）；训练协议与 RoBERTa 相同（5 折分组、早停、概率平均），OOF 为 3448 条袋外预测。\n"
        "5. 三视图融合：权重在训练集 OOF 概率上以 0.05 为步长做 231 组网格搜索，测试集只评估一次；95% CI 为与 RoBERTa 的配对 bootstrap。四视图融合（加入 DeBERTa）按同一方式在 1771 组权重上选择，袋外 0.6404 但测试集 0.6368，低于三视图，作为附加探索保留。\n"
        "6. 迁移任务：二分类 Macro-F1 为两类 F1 的平均；QNLI 使用 validation 抽样（种子 43，800 条），RoBERTa 为 3 轮句对微调。\n"
        "7. 数据效率：10%/30%/100% 各 5 个随机种子（42–46），报告均值与标准差。\n"
        "8. 级联与双视图融合（附加探索）：规则、阈值与权重均在训练集 5 折分组交叉验证上选择，测试集只评估一次。\n\n"
        "**数据文件对应**\n"
        "| 文件 | 内容 |\n|---|---|\n"
        "| metrics.json | 主任务五个基线模型指标、混淆矩阵、同源采访分组 |\n"
        "| finetune_metrics.json | RoBERTa 五折微调：配置、各折、OOF、测试集、逐折测试与验证曲线 |\n"
        "| duluth_metrics.json | DeBERTa（Duluth 方案）五折微调：配置、各折、OOF、测试集、逐折测试与验证曲线 |\n"
        "| ensemble_metrics.json | 三视图融合权重、OOF 与测试集结果、两两融合对比 |\n"
        "| ensemble4_metrics.json | 四视图融合（加入 DeBERTa）权重、OOF 与测试集结果、配对 bootstrap |\n"
        "| finetune10_metrics.json | RoBERTa 10 折微调：配置、各折、OOF、测试集、逐折测试与验证曲线 |\n"
        "| multitask_metrics.json | Clarity + Evasion 多任务 5 折：各折混合权重、OOF、测试集与两头单独结果 |\n"
        "| final_metrics.json | 最终融合权重、OOF、测试集、配对 bootstrap 与各单模型测试结果 |\n"
        "| roberta_analysis.json | 同源采访分组、错误互补、长度分桶（analyze_roberta.py） |\n"
        "| transfer_metrics.json | 迁移四行结果与数据效率（TF-IDF / E5，5 种子） |\n"
        "| transfer_finetune_metrics.json | QNLI RoBERTa 微调、数据效率（5 种子）与训练曲线 |\n"
        "| innovation_metrics.json | 袋外选择网格、双视图融合与级联的测试集结果（附加探索） |\n"
        "| predictions_*.csv | 逐样本 gold、prediction、confidence 与各类别概率 |\n\n"
        "**脚本对应**\n"
        "| 脚本 | 产出 |\n|---|---|\n"
        "| run_experiment.py | EDA、TF-IDF、E5、fig1–fig6 |\n"
        "| run_transfer.py | QNLI 迁移与数据效率（TF-IDF / E5） |\n"
        "| run_innovation.py | 双视图融合与级联、fig9–fig10 |\n"
        "| run_finetune.py | RoBERTa 五折句对微调、fig11–fig13、predictions_roberta*.csv |\n"
        "| run_ensemble.py | 三视图融合、fig14、predictions_fusion3.csv |\n"
        "| run_ensemble4.py | 四视图融合（加入 DeBERTa）、fig19、predictions_fusion4.csv |\n"
        "| run_duluth.py | DeBERTa-v3-base 五折句对微调（Duluth 方案）、fig15–fig16、predictions_deberta*.csv |\n"
        "| run_finetune10.py | RoBERTa-base 10 折句对微调、fig20–fig22、predictions_roberta10*.csv |\n"
        "| run_multitask.py | Clarity + Evasion 多任务 5 折微调、predictions_multitask*.csv |\n"
        "| run_final.py | 最终五视图融合、fig23–fig24、predictions_final.csv、final_metrics.json |\n"
        "| plot_duluth_compare.py | fig17（五模型对比）、fig18（类别 F1 对比） |\n"
        "| analyze_roberta.py | roberta_analysis.json、roberta_errors.txt |\n"
        "| run_transfer_finetune.py | QNLI RoBERTa 微调与数据效率、重绘 fig7 / fig8 |\n\n"
        "**已知限制**\n"
        "- unigram 两个 TF-IDF 配置未保存逐样本预测文件，只能通过“重训 TF-IDF”复核；\n"
        "- E5 编码依赖本机模型缓存（intfloat/e5-small-v2）与 GPU，首次加载约 10 秒；\n"
        "- RoBERTa 五折检查点约 2.5 GB、DeBERTa 五折检查点约 0.7 GB，未随代码缓存，实时判定仅对测试集样本显示其缓存概率；\n"
        "- 实时判定中的级联与双视图融合使用 OOF 选中的规则与权重，结果仅作演示，不构成新的评估。")
    st.caption("如发现报告数字与本平台复核值不一致，请以 predictions_*.csv 的重算结果为准并核对实验日志。")


# ===================== 侧边栏与路由 =====================
PAGES = {
    "总览": page_overview,
    "指标复核": page_verify,
    "样本浏览": page_samples,
    "实时判定": page_predict,
    "图表查看": page_figures,
    "迁移与数据效率": page_transfer,
    "使用说明": page_about,
}

with st.sidebar:
    st.markdown("## QEvasion 检验平台")
    st.caption("NLP 期末大作业 · 林潇杰 2025150064")
    page = st.radio("导航", list(PAGES.keys()), label_visibility="collapsed")
    st.divider()
    st.caption("数据目录：`outputs/`\n\n图表目录：`figures/`\n\n模型缓存：`outputs/models/`")
    st.caption("所有指标均由预测文件重新计算，与报告数值逐项对比。")

PAGES[page]()

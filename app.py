# -*- coding: utf-8 -*-
"""QEvasion 实验结果检验平台（Streamlit）。

用途：不依赖报告文字，直接从 outputs/ 的预测文件与模型缓存复核论文中的每个数字，
并支持浏览误判样本、输入新问答实时查看三个模型的概率与判定。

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
def test_frame():
    """测试集全文与元信息，用于样本浏览；离线缓存不可用时退回 CSV 截断文本。"""
    try:
        d = load_qevasion()["test"]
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


# ===================== 页面：总览 =====================
def page_overview():
    st.title("QEvasion 实验结果检验平台")
    st.caption("所有数字来自 outputs/ 下的预测文件与指标 JSON；本平台可逐项复核，不依赖报告中的表格。")

    m = read_json("metrics.json")
    t = read_json("transfer_metrics.json")
    inn = read_json("innovation_metrics.json")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("主任务最佳 Macro-F1（冻结 E5）", fmt(m["e5"]["macro_f1"]),
              help="QEvasion 测试集 308 条，TF-IDF 最佳为 0.4486，二者 95% 置信区间重叠")
    c2.metric("TF-IDF 最佳 Macro-F1", fmt(m["tfidf_bigram_balanced"]["macro_f1"]),
              help="unigram+bigram，class_weight=balanced")
    c3.metric("迁移任务 Macro-F1（QNLI E5）", fmt(t["e5_transfer"]["macro_f1"]),
              help="QNLI 验证集 800 条抽样")
    c4.metric("数据效率：TF-IDF 10% 相对完整训练", "93.7%",
              help="0.5370 / 0.5728；E5 为 86.6%")

    st.markdown("### 主任务结果（QEvasion 测试集 308 条）")
    rows = []
    for key, name, note in [
        ("majority", "多数类基线（全判 Ambivalent）", "Accuracy 高但少数类 F1 为 0"),
        ("tfidf_uni_nocw", "TF-IDF（unigram，无类别权重）", "偏向多数类"),
        ("tfidf_uni_balanced", "TF-IDF（unigram，balanced）", "少数类召回提升"),
        ("tfidf_bigram_balanced", "TF-IDF（unigram+bigram，balanced）", "最佳 TF-IDF"),
        ("e5", "冻结 E5-small + LR", "最佳单模型"),
    ]:
        v = m[key]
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
        "- **指标复核**：从 `predictions_*.csv` 重新计算 Accuracy、Macro-F1、类别级指标与混淆矩阵，与 `metrics.json` 逐项对比；还可现场重训 TF-IDF 三个配置与 E5 编码，独立复现报告数字。\n"
        "- **样本浏览**：按真实标签、预测标签、置信度、关键词筛选 308 条测试样本，查看全文与三类概率。\n"
        "- **实时判定**：输入任意英文问题与回答，查看基分类器（E5）、验证器（TF-IDF）与双视图融合的概率和判定。\n"
        "- **图表与迁移**：查看 fig1–fig10、QNLI 迁移与数据效率结果，并从迁移预测文件复核。")

    st.info("若只想快速验证报告可信度：进入“指标复核”，点“重训 TF-IDF 并对比”，约 15 秒即可看到重训结果与报告值的差异。")


# ===================== 页面：指标复核 =====================
def page_verify():
    st.title("指标复核")
    st.write("选择模型后，从对应预测文件重新计算指标，并与报告中的数值逐项对比。bootstrap 置信区间使用与实验相同的随机种子 42、1000 次重采样。")

    m = read_json("metrics.json")
    inn = read_json("innovation_metrics.json")

    options = {
        "多数类基线（全判 Ambivalent）": dict(csv="predictions_e5.csv", reported=m["majority"],
                                              mode="majority", note="由测试集 gold 构造全判 Ambivalent 的预测"),
        "TF-IDF + LR（unigram+bigram，balanced）": dict(csv="predictions_tfidf.csv",
                                                       reported=m["tfidf_bigram_balanced"], mode="csv",
                                                       note="最佳 TF-IDF 配置的逐样本预测"),
        "冻结 E5-small + LR": dict(csv="predictions_e5.csv", reported=m["e5"], mode="csv",
                                   note="基分类器，query/passage 前缀，512 子词"),
        "双视图概率融合（w=0.25）": dict(csv="predictions_fusion.csv", reported=inn["test"]["fusion"],
                                        mode="csv", note="E5 概率 0.25 + TF-IDF 概率 0.75"),
        "所选级联规则（trust_verifier，τ=0.5）": dict(csv="predictions_innovation.csv",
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


# ===================== 页面：样本浏览 =====================
def page_samples():
    st.title("样本浏览")
    tab1, tab2 = st.tabs(["主任务 QEvasion（测试集 308 条）", "迁移任务 QNLI（验证集 800 条）"])

    with tab1:
        model_map = {
            "TF-IDF + LR": "predictions_tfidf.csv",
            "冻结 E5-small + LR": "predictions_e5.csv",
            "双视图概率融合": "predictions_fusion.csv",
            "所选级联规则": "predictions_innovation.csv",
        }
        mname = st.selectbox("选择模型", list(model_map.keys()), key="samp_model")
        df = read_csv(model_map[mname]).copy()
        tf = test_frame()
        if tf is not None:
            df = df.drop(columns=[c for c in ["question", "answer"] if c in df.columns])
            df = df.merge(tf, on="id", how="left", suffixes=("", "_ds"))
            df["gold"] = df["gold_ds"] if "gold_ds" in df.columns else df["gold"]
            # 用数据集中的 gold 覆盖（CSV 中的 gold 与之一致）
            df["gold"] = tf.set_index("id").loc[df["id"], "gold"].to_numpy()
        else:
            st.warning("未能从离线缓存读取 QEvasion 全文，问题与回答显示为 CSV 中的前 120 字符。")

        c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.0, 1.6])
        gold_sel = c1.multiselect("真实标签", LABELS, default=LABELS, key="f_gold")
        pred_sel = c2.multiselect("预测标签", LABELS, default=LABELS, key="f_pred")
        only_err = c3.checkbox("只看误判", value=False, key="f_err")
        kw = c4.text_input("关键词（问题或回答包含）", "", key="f_kw")

        mask = df["gold"].isin(gold_sel) & df["prediction"].isin(pred_sel)
        if only_err:
            mask &= df["gold"] != df["prediction"]
        if kw.strip():
            k = kw.strip().lower()
            mask &= (df["question"].str.lower().str.contains(k, na=False)
                     | df["answer"].str.lower().str.contains(k, na=False))
        view = df[mask].reset_index(drop=True)
        st.caption(f"筛选结果 {len(view)} 条 / 全部 {len(df)} 条；误判 {int((view['gold'] != view['prediction']).sum())} 条")

        show_cols = ["id", "gold", "prediction", "confidence", "question"]
        head = view[show_cols].copy()
        head["question"] = head["question"].str.slice(0, 90) + "…"
        st.dataframe(head, width="stretch", hide_index=True, height=300)

        if len(view):
            ids = view["id"].tolist()
            sel_id = st.selectbox("查看某条样本详情", ids, key="samp_id")
            row = view[view["id"] == sel_id].iloc[0]
            st.markdown(f"**样本 #{int(row['id'])}　真实标签：{row['gold']}　预测：{row['prediction']}　置信度：{row['confidence']:.4f}**")
            st.markdown("**问题 question**")
            st.write(row["question"])
            st.markdown("**回答 interview_answer**")
            st.write(row["answer"])
            probs = [float(row[f"prob_{l}"]) for l in LABELS]
            st.plotly_chart(prob_bars(probs, LABELS, "三类概率"), width="content")
            if "evasion" in row and pd.notna(row.get("evasion")):
                st.caption(f"细粒度回避策略（evasion_label）：{row['evasion']}")

    with tab2:
        tmap = {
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


# ===================== 页面：实时判定 =====================
def page_predict():
    st.title("实时判定")
    st.write("输入英文问题与回答，查看基分类器（冻结 E5-small + LR）、验证器（TF-IDF + LR）与双视图融合的判定。模型读取 outputs/models/ 的缓存，不重新训练。")

    tf = test_frame()
    options = ["手动输入"]
    if tf is not None:
        options += [f"#{i}｜gold={tf.loc[i, 'gold']}" for i in tf.index]

    sel = st.selectbox("从测试集载入一条样本（可选）", options, key="pick_sample")
    if tf is not None and sel != "手动输入":
        idx = int(sel.split("｜")[0].strip("#"))
        if st.session_state.get("_loaded_sample") != idx:
            st.session_state["q_in"] = tf.loc[idx, "question"]
            st.session_state["a_in"] = tf.loc[idx, "answer"]
            st.session_state["_loaded_sample"] = idx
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
                w = float(read_json("innovation_metrics.json")["oof"]["fusion_selected"]["w_e5"])
                pf = w * pb + (1 - w) * pv
                inn = read_json("innovation_metrics.json")
                rule = inn["oof"]["selected"]["rule"]
                tau = float(inn["oof"]["selected"]["tau"])
                base_pred = np.array([int(np.argmax(pb))])
                ver_pred = np.array([int(np.argmax(pv))])
                casc, n_low = cascade_predict(rule, tau, base_pred, pb.reshape(1, -1), ver_pred)
                st.session_state["pred_result"] = dict(pb=pb, pv=pv, pf=pf,
                                                      base=ID2LABEL[int(base_pred[0])],
                                                      ver=ID2LABEL[int(ver_pred[0])],
                                                      fuse=ID2LABEL[int(np.argmax(pf))],
                                                      casc=ID2LABEL[int(casc[0])],
                                                      rule=rule, tau=tau, n_low=int(n_low), w=w)
            except Exception as e:
                st.error(f"模型加载或推理失败：{e}")

    if "pred_result" in st.session_state:
        r = st.session_state["pred_result"]
        st.divider()
        c1, c2, c3 = st.columns(3)
        for col, title, pred, probs, note in [
            (c1, "基分类器（冻结 E5-small + LR）", r["base"], r["pb"], "query/passage 前缀，512 子词"),
            (c2, "验证器（TF-IDF + LR）", r["ver"], r["pv"], "unigram+bigram，balanced"),
            (c3, "双视图概率融合", r["fuse"], r["pf"], f"E5 权重 w={r['w']:.2f}"),
        ]:
            with col:
                st.markdown(f"**{title}**")
                st.metric("预测", pred, help=note)
                st.plotly_chart(prob_bars([float(x) for x in probs], LABELS, "三类概率"),
                                width="stretch")
        st.markdown(f"**所选级联规则**：规则 `{r['rule']}`，阈值 τ={r['tau']:.2f}；"
                    f"基分类器置信度低于 τ 才进入验证，本次该样本{'进入' if r['n_low'] else '未进入'}验证，"
                    f"级联判定为 **{r['casc']}**。")
        st.caption("级联规则与阈值来自训练集 5 折分组交叉验证（按采访 url 分组），测试集只评估一次；规则为 trust_verifier 时，低置信样本直接采用验证器判定。")


# ===================== 页面：图表查看 =====================
FIG_INFO = [
    ("fig1_label_distribution.png", "图 1  清晰度标签分布（左：训练集；右：测试集）",
     "训练集 Ambivalent 2040 条、Clear Reply 1052 条、Clear Non-Reply 356 条；测试集为 206、79、23 条。测试集 Ambivalent 占比更高，少数类仅 23 条。"),
    ("fig2_length_distribution.png", "图 2  回答长度分布（左：直方图；右：按标签箱线图）",
     "回答长度右偏，均值 293.57 词高于中位数 207 词；三类长度中位数接近，长度本身不足以区分清晰度。"),
    ("fig3_evasion_distribution.png", "图 3  细粒度回避策略分布（训练集 evasion_label）",
     "Explicit 最多，其次为 Dodging、Implicit、General 与 Deflection；细粒度分布解释了粗粒度边界为何模糊。"),
    ("fig4_source_leakage.png", "图 4  同源采访重叠分析",
     "测试集 118/308（38.31%）的采访 url 出现在训练集；重叠组与非重叠组的 Macro-F1 接近，未观察到明显分数膨胀。"),
    ("fig5_tfidf_confusion.png", "图 5  TF-IDF + LR 混淆矩阵（测试集 308 条）",
     "Clear Reply 79 条中判对 25 条、48 条判为 Ambivalent；Ambivalent 206 条中 66 条判为 Clear Reply。"),
    ("fig6_e5_confusion.png", "图 6  冻结 E5-small + LR 混淆矩阵（测试集 308 条）",
     "Clear Reply 判对 26 条、44 条判为 Ambivalent；Ambivalent 中 51 条判为 Clear Reply，错误结构与 TF-IDF 一致。"),
    ("fig7_data_efficiency.png", "图 7  QNLI 数据效率扩展（5 个随机种子，误差棒为标准差）",
     "10% 标注下 TF-IDF 达完整训练的 93.7%，E5 为 86.6%；E5 在 100% 时高出 7.41 个百分点。"),
    ("fig8_transfer_compare.png", "图 8  QNLI 迁移对比",
     "多数类基线 0.3367，直接迁移 0.5459，适配后 0.5728，冻结 E5 0.6469。"),
    ("fig9_innovation_dev.png", "图 9  袋外选择过程（上：硬规则级联随阈值；下：融合权重）",
     "规则与阈值、融合权重均在训练集 5 折分组交叉验证上选择，测试集只评估一次。"),
    ("fig10_innovation_test.png", "图 10  测试集对比（四种方法）",
     "基分类器 0.4537、验证器 0.4486、级联 0.4400、融合 0.4595；级联下降 1.37 个百分点，融合上升 0.58 个百分点，均不显著。"),
]


def page_figures():
    st.title("图表查看")
    names = [x[1] for x in FIG_INFO]
    sel = st.selectbox("选择图表", names)
    fn, cap, note = next(x for x in FIG_INFO if x[1] == sel)
    path = os.path.join(FIG_DIR, fn)
    if os.path.exists(path):
        st.image(path, caption=cap, width="stretch")
    else:
        st.warning(f"未找到 {fn}，请先运行 run_experiment.py / run_transfer.py / run_innovation.py 生成图表。")
    st.markdown(f"**读图要点**：{note}")
    st.caption("图表由脚本直接生成，数据源与“指标复核”页一致；图片文件位于 figures/。")


# ===================== 页面：迁移与数据效率 =====================
def page_transfer():
    st.title("迁移与数据效率")
    t = read_json("transfer_metrics.json")
    st.markdown("### QNLI 迁移结果（验证集 800 条）")
    rows = []
    for key, name in [("majority", "多数类基线（全判 entailment）"), ("direct_transfer", "直接迁移（源域词表）"),
                      ("adapted_train", "适配后训练（目标域词表）"), ("e5_transfer", "冻结 E5-small + LR")]:
        v = t[key]
        rows.append({"设置": name, "Accuracy": fmt(v["accuracy"]), "Macro-F1": fmt(v["macro_f1"]),
                     "95% CI": f"[{v['macro_f1_ci95'][0]:.3f}, {v['macro_f1_ci95'][1]:.3f}]"})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.markdown("#### 从迁移预测文件复核")
    map_ = {"直接迁移": ("predictions_transfer_direct.csv", "direct_transfer"),
            "适配后训练": ("predictions_transfer_adapted.csv", "adapted_train"),
            "冻结 E5-small + LR": ("predictions_transfer_e5.csv", "e5_transfer")}
    sel = st.selectbox("选择迁移模型复核", list(map_.keys()), key="tv_sel")
    csv_name, key = map_[sel]
    df = read_csv(csv_name)
    rec = binary_metrics(df)
    rep = t[key]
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
    rows = []
    for frac in ["10%", "30%", "100%"]:
        d = t["data_efficiency"][frac]
        rows.append({
            "训练比例": frac, "样本数": d["n_train"],
            "TF-IDF Macro-F1": f"{d['tfidf']['macro_f1_mean']:.4f} ± {d['tfidf']['macro_f1_std']:.4f}",
            "E5 Macro-F1": f"{d['e5']['macro_f1_mean']:.4f} ± {d['e5']['macro_f1_std']:.4f}",
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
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
        "3. 迁移任务：二分类 Macro-F1 为两类 F1 的平均；QNLI 使用 validation 抽样（种子 43，800 条）。\n"
        "4. 级联与融合：规则、阈值与权重均在训练集 5 折分组交叉验证（按 url 分组）选择，测试集只评估一次。\n\n"
        "**数据文件对应**\n"
        "| 文件 | 内容 |\n|---|---|\n"
        "| metrics.json | 主任务五个模型指标、混淆矩阵、同源采访分组 |\n"
        "| transfer_metrics.json | 迁移四行结果与数据效率（10/30/100%，5 种子） |\n"
        "| innovation_metrics.json | 袋外选择网格、级联与融合的测试集结果 |\n"
        "| predictions_*.csv | 逐样本 gold、prediction、confidence 与各类别概率 |\n\n"
        "**已知限制**\n"
        "- unigram 两个 TF-IDF 配置未保存逐样本预测文件，只能通过“重训 TF-IDF”复核；\n"
        "- E5 编码依赖本机模型缓存（intfloat/e5-small-v2）与 GPU，首次加载约 10 秒；\n"
        "- 实时判定中的级联使用 OOF 选中的规则与阈值，结果仅作演示，不构成新的评估。")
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

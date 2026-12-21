# -*- coding: utf-8 -*-
"""公共工具：标签体系、随机种子、数据适配器、评价指标与预测文件输出。

所有实验脚本共用本模块，保证数据划分、标签映射、评价口径与输出格式一致。
"""
import os
import csv
import json
import time
import random

import numpy as np

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

SEED = 42

# 数据文件中的标签命名与论文术语的对应关系
LABELS = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for i, label in enumerate(LABELS)}
NAME_MAP = {"Ambivalent Reply": "Ambivalent"}

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "outputs")
FIG_DIR = os.path.join(ROOT, "figures")
CONFIG_DIR = os.path.join(ROOT, "configs")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def load_adapter_config(name):
    """读取 configs/ 下的字段与标签映射配置，返回统一适配器字典。"""
    path = name if os.path.isabs(name) else os.path.join(CONFIG_DIR, name)
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    required = ["dataset_name", "text_a_column", "text_b_column", "label_column",
                "label_mapping", "label_names"]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise KeyError(f"适配器配置缺少字段: {missing}")
    return cfg


def set_seed(seed=SEED):
    """固定 Python / NumPy / PyTorch 随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


class Tee:
    """同时向控制台与日志文件输出。"""

    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")
        self.stdout = os.sys.stdout

    def write(self, msg):
        self.stdout.write(msg)
        self.file.write(msg)

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def isatty(self):
        return False

    @property
    def encoding(self):
        return "utf-8"

    def close(self):
        self.file.close()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def normalize_label(raw):
    text = str(raw).strip()
    return NAME_MAP.get(text, text)


def load_qevasion():
    """读取 QEvasion，并整理为统一字段：text_a / text_b / label / group。"""
    from datasets import load_dataset

    ds = load_dataset("ailsntua/QEvasion")
    data = {}
    for split in ("train", "test"):
        part = ds[split]
        questions = [str(x) for x in part["question"]]
        answers = [str(x) for x in part["interview_answer"]]
        labels = [normalize_label(x) for x in part["clarity_label"]]
        records = {
            "question": questions,
            "answer": answers,
            "label": labels,
            "y": np.array([LABEL2ID[x] for x in labels], dtype=int),
            "url": [str(x) for x in part["url"]],
            "title": [str(x) for x in part["title"]],
            "president": [str(x) for x in part["president"]],
            "date": [str(x) for x in part["date"]],
            "evasion": [str(x) for x in part["evasion_label"]],
            "text_a": questions,
            "text_b": answers,
            "group": [str(x) for x in part["url"]],
            "n": len(questions),
        }
        data[split] = records
    return data


def pair_text(questions, answers, sep=" [SEP] "):
    return [q + sep + a for q, a in zip(questions, answers)]


def bootstrap_macro_f1(y_true, y_pred, n_boot=1000, seed=SEED):
    """对 Macro-F1 做样本级 bootstrap，返回 95% 置信区间。"""
    from sklearn.metrics import f1_score

    rng = np.random.RandomState(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    values = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        values.append(f1_score(y_true[idx], y_pred[idx], average="macro"))
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def evaluate(y_true, y_pred, labels=None, n_boot=1000):
    """统一评价：Accuracy、Macro-P/R/F1、类别级指标、混淆矩阵与置信区间。"""
    from sklearn.metrics import (accuracy_score, f1_score, precision_recall_fscore_support,
                                 confusion_matrix)
    labels = list(range(len(LABELS))) if labels is None else labels
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    lo, hi = bootstrap_macro_f1(y_true, y_pred, n_boot=n_boot)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(np.mean(p)),
        "macro_recall": float(np.mean(r)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro")),
        "macro_f1_ci95": [lo, hi],
        "per_class": {
            ID2LABEL[labels[i]]: {
                "precision": float(p[i]), "recall": float(r[i]),
                "f1": float(f[i]), "support": int(s[i]),
            } for i in range(len(labels))
        },
        "confusion_matrix": cm.tolist(),
    }


def save_predictions(path, ids, y_true, y_pred, proba, questions=None, answers=None,
                     labels=None):
    """按样本输出 gold、prediction、各类别概率与置信度。"""
    labels = LABELS if labels is None else labels
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["id", "gold", "prediction", "confidence"] + [f"prob_{l}" for l in labels]
        if questions is not None:
            header += ["question", "answer"]
        writer.writerow(header)
        for i, idx in enumerate(ids):
            row = [idx, labels[int(y_true[i])], labels[int(y_pred[i])],
                   f"{float(np.max(proba[i])):.6f}"]
            row += [f"{float(proba[i][c]):.6f}" for c in range(len(labels))]
            if questions is not None:
                row += [str(questions[i])[:120], str(answers[i])[:120]]
            writer.writerow(row)


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

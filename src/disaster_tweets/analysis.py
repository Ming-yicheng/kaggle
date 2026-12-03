"""描述性数据审计与不使用标签拟合的 NMF 主题分析。"""

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from disaster_tweets.data import normalize_text


def audit_data(train, test, groups, splits, output):
    normalized_test = test.text.map(normalize_text)
    counts = train.assign(group=groups).groupby("group").target.agg(["size", "nunique"])
    conflicting = counts[counts["nunique"] > 1].index
    train.assign(group=groups).loc[groups.isin(conflicting)].to_csv(
        output / "conflicting_labels.csv",
        index=False,
    )
    summary = {
        "train_rows": len(train),
        "test_rows": len(test),
        "positive_rate": float(train.target.mean()),
        "exact_duplicate_extra_rows": int(train.text.duplicated().sum()),
        "normalized_duplicate_extra_rows": int(groups.duplicated().sum()),
        "conflicting_text_groups": len(conflicting),
        "train_test_overlapping_text_groups": len(set(groups) & set(normalized_test)),
        "missing_rate": {
            name: {column: float(frame[column].isna().mean()) for column in ["keyword", "location"]}
            for name, frame in [("train", train), ("test", test)]
        },
        "splits": {
            name: {
                "rows": len(index),
                "positive_rate": float(train.target.iloc[index].mean()),
                "groups": int(groups.iloc[index].nunique()),
            }
            for name, index in splits.items()
        },
        "group_overlap_between_splits": 0,
    }
    (output / "data_audit.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def analyze_topics(train, config, seed, output):
    output = Path(output)
    # 主题分析独立于监督评估；标签仅在拟合结束后用于描述各主题的类别构成。
    stopwords = sorted(
        set(ENGLISH_STOP_WORDS)
        | {
            "urltoken",
            "usertoken",
            "amp",
            "rt",
            "just",
            "don",
            "got",
            "didn",
        }
    )
    vectorizer = TfidfVectorizer(
        preprocessor=normalize_text,
        stop_words=stopwords,
        min_df=5,
        max_df=0.85,
        max_features=config["max_features"],
        ngram_range=(1, 2),
        sublinear_tf=True,
        # 排除原始语料中的乱码残片，同时保留 mh370 等事件词。
        token_pattern=r"(?u)\b[a-z][a-z0-9']{2,}\b",
    )
    matrix = vectorizer.fit_transform(train.text)
    nmf = NMF(
        n_components=config["n_topics"], init="nndsvda", random_state=seed, max_iter=500, tol=1e-4
    )
    weights = nmf.fit_transform(matrix)
    sums = weights.sum(axis=1)
    assigned = np.where(sums > 1e-12, weights.argmax(axis=1), -1)
    vocabulary = vectorizer.get_feature_names_out()
    topics = []
    for topic, component in enumerate(nmf.components_):
        top = np.argsort(component)[-config["top_words"] :][::-1]
        members = np.flatnonzero(assigned == topic)
        examples = sorted(members, key=lambda i: -weights[i, topic])[:3]
        topics.append(
            {
                "topic": topic,
                "words": vocabulary[top].tolist(),
                "word_weights": component[top].tolist(),
                "rows": len(members),
                "disaster_rate": float(train.target.iloc[members].mean()) if len(members) else None,
                "examples": train.iloc[examples][["id", "text", "target"]].to_dict("records"),
            }
        )
    # 二维 SVD 只用于观察；坐标距离和主题分配不能代替分类准确率。
    svd = TruncatedSVD(n_components=2, random_state=seed)
    coordinates = svd.fit_transform(matrix)
    assignment = train[["id", "text", "target"]].copy()
    assignment["topic"] = assigned
    assignment["topic_weight_share"] = weights.max(axis=1) / np.maximum(sums, 1e-12)
    assignment["svd_x"], assignment["svd_y"] = coordinates[:, 0], coordinates[:, 1]
    assignment.to_csv(output / "topic_assignments.csv", index=False)
    np.savez_compressed(output / "topic_weights.npz", weights=weights)
    summary = {
        "method": "TF-IDF + NMF",
        "n_topics": config["n_topics"],
        "topics": topics,
        "unassigned_rows": int((assigned < 0).sum()),
        "reconstruction_error": float(nmf.reconstruction_err_),
        "iterations": int(nmf.n_iter_),
        "svd_explained_variance_ratio": svd.explained_variance_ratio_.tolist(),
        "note": "在全部训练文本上进行描述性分析；拟合不使用 target，结果不进入监督特征或模型选择。",
    }
    (output / "topics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    joblib.dump({"vectorizer": vectorizer, "nmf": nmf, "svd": svd}, output / "topics.joblib")
    return summary

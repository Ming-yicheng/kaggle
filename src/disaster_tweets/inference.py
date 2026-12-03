"""加载最终模型，复用训练时的预处理与阈值。"""

import json
from pathlib import Path

import joblib
import numpy as np

from disaster_tweets.baselines import decision_scores


def predict(artifacts, texts, model_name=None, device="cpu"):
    output = Path(artifacts)
    metrics = json.loads((output / "metrics.json").read_text())
    name = model_name or metrics["selected_model"]
    if name not in metrics["models"]:
        raise ValueError(f"模型不在当前实验中：{name}")
    if name in {"logistic_regression", "linear_svm"}:
        model = joblib.load(output / f"{name}_final.joblib")
        scores = decision_scores(model, texts) if texts else np.array([], dtype=float)
    elif name == "textcnn":
        from disaster_tweets.neural import load_textcnn, predict_textcnn

        model, vocabulary, config = load_textcnn(output / "textcnn_final.pt", device)
        scores = predict_textcnn(model, vocabulary, texts, config)
    else:
        from disaster_tweets.transformer import load_transformer, predict_transformer

        model, tokenizer, config = load_transformer(output / "deberta_final", device)
        scores = predict_transformer(model, tokenizer, texts, config)
    candidate = metrics["models"][name]
    return scores, (scores >= candidate["threshold"]).astype(int), name, candidate["score_type"]

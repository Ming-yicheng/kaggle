"""对实际训练产物做交叉校验，并重新加载最终模型验证提交预测。"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from disaster_tweets.data import load_data, normalize_text
from disaster_tweets.inference import predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    args = parser.parse_args()
    output = Path(args.artifacts)
    train, test, _ = load_data(args.data_dir)
    metrics = json.loads((output / "metrics.json").read_text())
    splits = pd.read_csv(output / "splits.csv")
    assert set(splits.id) == set(train.id) and not splits.id.duplicated().any()
    split_texts = splits.merge(train[["id", "text"]], on="id", validate="one_to_one")
    split_texts["normalized"] = split_texts.text.map(normalize_text)
    assert split_texts.groupby("normalized").split.nunique().max() == 1
    assert metrics["selected_model"] == max(
        metrics["models"],
        key=lambda name: metrics["models"][name]["validation"]["f1"],
    )
    held = pd.read_csv(output / "holdout_predictions.csv")
    assert set(held.id) == set(splits.loc[splits.split == "holdout", "id"])
    for name, candidate in metrics["models"].items():
        predicted = (held[f"{name}_score"] >= candidate["threshold"]).astype(int)
        np.testing.assert_array_equal(predicted, held[f"{name}_prediction"])
        assert abs(f1_score(held.target, predicted) - candidate["holdout"]["f1"]) < 1e-12
        submission = pd.read_csv(output / f"submission_{name}.csv")
        assert submission.id.equals(test.id)
        # 全部测试文本重新推理，确认保存加载后仍能重现已交付的提交文件。
        _, reloaded, _, _ = predict(output, test.text.tolist(), model_name=name, device=args.device)
        np.testing.assert_array_equal(reloaded, submission.target)
        print(f"通过：{name}，留出指标一致，模型重新加载后 3,263 条提交预测完全一致")
    chosen = pd.read_csv(output / f"submission_{metrics['selected_model']}.csv")
    pd.testing.assert_frame_equal(chosen, pd.read_csv(output / "submission.csv"))
    print("通过：分组无泄漏，验证集选模一致，主提交文件正确")


if __name__ == "__main__":
    main()

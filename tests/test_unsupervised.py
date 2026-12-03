"""无监督拟合不得随标签变化，标签只参与事后的描述统计。"""

import numpy as np
import pandas as pd

from disaster_tweets.analysis import analyze_topics


def test_nmf_topics_do_not_depend_on_labels(tmp_path):
    texts = [f"wildfire smoke rescue {'today' if i % 2 else 'update'}" for i in range(6)]
    texts += [f"sunny holiday beach {'today' if i % 2 else 'update'}" for i in range(6)]
    train = pd.DataFrame({"id": range(12), "text": texts, "target": [1] * 6 + [0] * 6})
    config = {"n_topics": 2, "max_features": 50, "top_words": 3}
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    a = analyze_topics(train, config, seed=42, output=first)
    b = analyze_topics(train.assign(target=1 - train.target), config, seed=42, output=second)
    assert [topic["words"] for topic in a["topics"]] == [topic["words"] for topic in b["topics"]]
    with np.load(first / "topic_weights.npz") as x, np.load(second / "topic_weights.npz") as y:
        np.testing.assert_allclose(x["weights"], y["weights"])
    for x, y in zip(a["topics"], b["topics"], strict=True):
        assert x["disaster_rate"] == 1 - y["disaster_rate"]

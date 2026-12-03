"""验证影响评估可信度的数据约束，而非只检查函数是否能调用。"""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from disaster_tweets.data import make_splits, normalize_text, validate_frames
from disaster_tweets.metrics import grouped_bootstrap_f1, select_threshold
from disaster_tweets.pipeline import validate_submission


def frames():
    train = pd.DataFrame(
        {
            "id": [1, 2],
            "text": ["fire nearby", "nice weather"],
            "keyword": [None, "weather"],
            "location": [None, None],
            "target": [1, 0],
        }
    )
    test = train.drop(columns="target").assign(id=[3, 4])
    sample = pd.DataFrame({"id": [3, 4], "target": [0, 0]})
    return train, test, sample


def test_missing_optional_metadata_is_valid():
    validate_frames(*frames(), strict=False)


@pytest.mark.parametrize(
    "corruption", ["duplicate_id", "empty_text", "invalid_target", "reordered_sample"]
)
def test_corrupt_data_rejected(corruption):
    train, test, sample = frames()
    if corruption == "duplicate_id":
        train.loc[1, "id"] = 1
    elif corruption == "empty_text":
        test.loc[0, "text"] = " "
    elif corruption == "invalid_target":
        train.loc[0, "target"] = 2
    else:
        sample = sample.iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError):
        validate_frames(train, test, sample, strict=False)


def test_duplicate_groups_never_cross_boundaries_even_with_conflicting_labels():
    records = []
    for group in range(100):
        for duplicate in range(2):
            records.append(
                {
                    "text": f"event {group} https://site/{duplicate}",
                    "target": (group + duplicate) % 2,
                }
            )
    train = pd.DataFrame(records)
    splits, groups = make_splits(train)
    partition = {}
    for name, index in splits.items():
        for text in groups.iloc[index]:
            assert text not in partition or partition[text] == name
            partition[text] = name
    assert sum(map(len, splits.values())) == len(train)
    assert set(np.concatenate(list(splits.values()))) == set(range(len(train)))
    repeated, _ = make_splits(train)
    for name in splits:
        np.testing.assert_array_equal(splits[name], repeated[name])


def test_preprocessing_keeps_negation_and_normalizes_reference():
    result = normalize_text("NOT a #disaster &amp; @someone https://example.org")
    assert "not" in result and "disaster" in result
    assert "usertoken" in result and "urltoken" in result
    assert normalize_text("Fire https://one.org") == normalize_text("Fire https://two.org")


def test_validation_threshold_maximizes_positive_f1():
    y = np.array([0, 0, 1, 0, 1, 1])
    scores = np.array([0.01, 0.04, 0.12, 0.2, 0.3, 0.4])
    threshold = select_threshold(y, scores, default=0.5)
    assert f1_score(y, scores >= threshold) == max(f1_score(y, scores >= t) for t in scores)


def test_grouped_confidence_interval_reproducible():
    y, prediction = [0, 1, 0, 1, 1, 0], [0, 1, 1, 1, 0, 0]
    groups = ["a", "b", "c", "d", "d", "e"]
    interval = grouped_bootstrap_f1(y, prediction, groups, seed=42, repetitions=40)
    assert interval == grouped_bootstrap_f1(y, prediction, groups, seed=42, repetitions=40)
    assert 0 <= interval[0] <= interval[1] <= 1


def test_submission_requires_exact_id_order():
    _, test, sample = frames()
    validate_submission(sample, test)
    with pytest.raises(ValueError):
        validate_submission(sample.iloc[::-1].reset_index(drop=True), test)

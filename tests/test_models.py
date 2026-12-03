"""检查词表隔离、模型持久化和神经网络真实反向传播。"""

import joblib
import numpy as np
import torch

from disaster_tweets.baselines import build_pipeline, decision_scores
from disaster_tweets.neural import (
    TextCNN,
    build_vocabulary,
    encode_texts,
    load_textcnn,
    predict_textcnn,
    save_textcnn,
)


def test_tfidf_does_not_learn_unseen_evaluation_words(tmp_path):
    config = {"word_features": 100, "char_features": 100}
    texts = [
        "fire rescue warning",
        "fire rescue danger",
        "fire rescue urgent",
        "nice happy sunny",
        "nice happy day",
        "nice happy morning",
    ]
    for name in ["logistic_regression", "linear_svm"]:
        model = build_pipeline(name, config, seed=42).fit(texts, [1, 1, 1, 0, 0, 0])
        unseen = ["secretholdoutword"]
        before = model.named_steps["features"].get_feature_names_out().copy()
        score = decision_scores(model, unseen)
        after = model.named_steps["features"].get_feature_names_out()
        np.testing.assert_array_equal(before, after)
        assert not any("secretholdoutword" in feature for feature in after)
        path = tmp_path / f"{name}.joblib"
        joblib.dump(model, path)
        np.testing.assert_allclose(score, decision_scores(joblib.load(path), unseen))


def test_neural_unknown_tokens_and_checkpoint_roundtrip(tmp_path):
    config = {
        "embedding_dim": 8,
        "filters": 4,
        "kernels": [3, 5],
        "dropout": 0.1,
        "max_length": 10,
        "batch_size": 2,
    }
    vocabulary = build_vocabulary(["fire rescue", "happy weather"], 30)
    encoded = encode_texts(["never-seen-token", ""], vocabulary, 10)
    assert (encoded[:, 0] == 1).all()
    model = TextCNN(len(vocabulary), config)
    tokens = torch.tensor(encode_texts(["fire rescue", "happy weather"], vocabulary, 10))
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        model(tokens), torch.tensor([1.0, 0.0])
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert model.embedding.weight.grad.abs().sum() > 0
    path = tmp_path / "model.pt"
    save_textcnn(path, model, vocabulary, config)
    restored, vocab, restored_config = load_textcnn(path)
    np.testing.assert_allclose(
        predict_textcnn(model, vocabulary, ["fire rescue"], config),
        predict_textcnn(restored, vocab, ["fire rescue"], restored_config),
    )


def test_deberta_attention_supports_forward_and_backward():
    from transformers import DebertaV2Config, DebertaV2ForSequenceClassification

    config = DebertaV2Config(
        vocab_size=30,
        hidden_size=24,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=48,
        max_position_embeddings=32,
        relative_attention=True,
        pos_att_type=["p2c", "c2p"],
        num_labels=2,
    )
    model = DebertaV2ForSequenceClassification(config)
    output = model(
        input_ids=torch.randint(1, 30, (2, 8)),
        attention_mask=torch.ones(2, 8),
        labels=torch.tensor([0, 1]),
    )
    output.loss.backward()
    assert output.logits.shape == (2, 2)
    assert torch.isfinite(output.loss)
    assert any(parameter.grad is not None for parameter in model.parameters())

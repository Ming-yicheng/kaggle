"""端到端实验编排：先选择模型，再评估，最后全量重训生成提交。"""

import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import logging
import platform
import time
from functools import partial
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import yaml

from disaster_tweets.analysis import analyze_topics, audit_data
from disaster_tweets.baselines import build_pipeline, decision_scores, tune_baseline
from disaster_tweets.data import download_data, load_data, make_splits, sha256
from disaster_tweets.metrics import classification_metrics, grouped_bootstrap_f1, select_threshold
from disaster_tweets.neural import predict_textcnn, save_textcnn, seed_everything, train_textcnn

LOGGER = logging.getLogger(__name__)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def load_config(path):
    config = yaml.safe_load(Path(path).read_text())
    if config["gpu_model"] not in {"deberta", "textcnn", "none"}:
        raise ValueError("gpu_model 必须为 deberta / textcnn / none")
    if any(k % 2 == 0 for k in config["neural"]["kernels"]):
        raise ValueError("TextCNN 卷积核长度必须为奇数")
    if config["transformer"]["gradient_accumulation"] < 1:
        raise ValueError("梯度累积步数必须为正整数")
    return config


def _save_candidate(output, name, candidate, scores, history=None):
    np.savez_compressed(output / f"{name}_scores.npz", **scores)
    write_json(output / f"{name}_candidate.json", {"metrics": candidate, "history": history})


def _load_candidate(output, name):
    metadata = output / f"{name}_candidate.json"
    scores = output / f"{name}_scores.npz"
    if not metadata.exists() or not scores.exists():
        return None
    saved = json.loads(metadata.read_text())
    with np.load(scores) as arrays:
        prediction = {key: arrays[key] for key in arrays.files}
    return saved["metrics"], prediction, saved["history"]


def run_experiment(config, resume=False):
    seed = config["seed"]
    seed_everything(seed)
    output, report = Path(config["output_dir"]), Path(config["report_dir"])
    output.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    # 每个实验有独立目录，避免误覆盖已有可复现结果。
    if (output / "config.json").exists():
        if not resume:
            raise FileExistsError(f"{output} 已有实验，请使用 --resume 或更换输出目录")
        if json.loads((output / "config.json").read_text()) != config:
            raise ValueError("续跑必须使用完全相同的配置；新实验请更换输出目录")
    download_data(config["data_dir"])
    train, test, _ = load_data(config["data_dir"])
    data_hashes = {
        name: sha256(Path(config["data_dir"]) / name)
        for name in ["train.csv", "test.csv", "sample_submission.csv"]
    }
    if (
        resume
        and (output / "data_hashes.json").exists()
        and json.loads((output / "data_hashes.json").read_text()) != data_hashes
    ):
        raise ValueError("数据发生变化，不能继续旧实验")
    write_json(output / "data_hashes.json", data_hashes)
    splits, groups = make_splits(train, seed, **config["split"])
    split_frame = train[["id", "target"]].copy()
    split_frame["group_hash"] = groups.map(lambda text: hashlib.sha256(text.encode()).hexdigest())
    for name, index in splits.items():
        split_frame.loc[index, "split"] = name
    split_frame.to_csv(output / "splits.csv", index=False)
    write_json(output / "config.json", config)
    audit = audit_data(train, test, groups, splits, output)
    fit, validation, holdout = (
        train.iloc[splits[key]] for key in ["train", "validation", "holdout"]
    )
    LOGGER.info("分组切分：%s", audit["splits"])
    candidates, predictions, histories = {}, {}, {}
    for name in ["logistic_regression", "linear_svm"]:
        cached = _load_candidate(output, name) if resume else None
        if cached:
            candidates[name], predictions[name], _ = cached
            LOGGER.info("复用已完成的评估：%s", name)
            continue
        LOGGER.info("训练 %s：训练分区内 3 折分组交叉验证", name)
        start = time.perf_counter()
        model, cv_results, best_c = tune_baseline(
            name,
            fit.text,
            fit.target,
            groups.iloc[splits["train"]],
            config["baseline"],
            seed,
        )
        validation_scores = decision_scores(model, validation.text)
        threshold = select_threshold(
            validation.target, validation_scores, 0.5 if name == "logistic_regression" else 0.0
        )
        candidates[name] = {
            "threshold": threshold,
            "best_C": best_c,
            "cv_results": cv_results,
            "validation": classification_metrics(validation.target, validation_scores, threshold),
            "fit_seconds": time.perf_counter() - start,
            "score_type": "probability" if name == "logistic_regression" else "margin",
        }
        predictions[name] = {
            "validation": validation_scores,
            "holdout": decision_scores(model, holdout.text),
        }
        joblib.dump(model, output / f"{name}_evaluation.joblib")
        _save_candidate(output, name, candidates[name], predictions[name])
        LOGGER.info("%s validation F1 %.4f", name, candidates[name]["validation"]["f1"])
    gpu_name = config["gpu_model"]
    cached_gpu = _load_candidate(output, gpu_name) if resume and gpu_name != "none" else None
    if gpu_name == "deberta":
        from disaster_tweets.transformer import (
            predict_transformer,
            save_transformer,
            train_transformer,
        )
    if cached_gpu:
        candidates[gpu_name], predictions[gpu_name], histories[gpu_name] = cached_gpu
        LOGGER.info("复用已完成的评估：%s", gpu_name)
    elif gpu_name != "none":
        start = time.perf_counter()
        if gpu_name == "deberta":
            gpu_config = config["transformer"]
            model, tokenizer, history, stats = train_transformer(
                fit.text.tolist(),
                fit.target,
                gpu_config,
                seed,
                validation=(validation.text.tolist(), validation.target),
            )
            scorer = partial(predict_transformer, model, tokenizer, config=gpu_config)
            save_transformer(output / "deberta_evaluation", model, tokenizer, gpu_config)
        else:
            gpu_config = config["neural"]
            model, vocabulary, history, stats = train_textcnn(
                fit.text.tolist(),
                fit.target,
                gpu_config,
                seed,
                validation=(validation.text.tolist(), validation.target),
            )
            scorer = partial(predict_textcnn, model, vocabulary, config=gpu_config)
            save_textcnn(output / "textcnn_evaluation.pt", model, vocabulary, gpu_config)
        validation_scores = scorer(validation.text)
        threshold = select_threshold(validation.target, validation_scores, 0.5)
        predictions[gpu_name] = {"validation": validation_scores, "holdout": scorer(holdout.text)}
        candidates[gpu_name] = {
            "threshold": threshold,
            "validation": classification_metrics(validation.target, validation_scores, threshold),
            "fit_seconds": time.perf_counter() - start,
            "score_type": "probability",
            "training": stats,
        }
        histories[gpu_name] = history
        _save_candidate(output, gpu_name, candidates[gpu_name], predictions[gpu_name], history)
        del model, scorer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    # 模型选择只看验证集，随后才计算留出集指标。禁止根据留出分数改变选择。
    winner = max(candidates, key=lambda name: candidates[name]["validation"]["f1"])
    LOGGER.info("验证集选定模型：%s。现在进行一次留出评估。", winner)
    held_predictions = holdout[["id", "text", "target"]].copy()
    validation_predictions = validation[["id", "text", "target"]].copy()
    for name, candidate in candidates.items():
        scores = predictions[name]["holdout"]
        candidate["holdout"] = classification_metrics(
            holdout.target, scores, candidate["threshold"]
        )
        candidate["holdout"]["f1_ci95"] = grouped_bootstrap_f1(
            holdout.target,
            scores >= candidate["threshold"],
            groups.iloc[splits["holdout"]],
            seed,
        )
        for frame, key in [(held_predictions, "holdout"), (validation_predictions, "validation")]:
            frame[f"{name}_score"] = predictions[name][key]
            frame[f"{name}_prediction"] = (predictions[name][key] >= candidate["threshold"]).astype(
                int
            )
    held_predictions.to_csv(output / "holdout_predictions.csv", index=False)
    validation_predictions.to_csv(output / "validation_predictions.csv", index=False)
    # 多数类基线预测全为 0，正类 F1 为 0，便于说明任务难度。
    majority = int(fit.target.mode().iloc[0])
    dummy_scores = np.full(len(holdout), majority, dtype=float)
    metrics = {
        "selection_metric": "validation_f1",
        "selected_model": winner,
        "models": candidates,
        "dummy_holdout": classification_metrics(holdout.target, dummy_scores, 0.5),
        "protocol": "分组训练/验证/留出；训练内CV选C；验证选轮数、阈值及模型；留出仅评估一次。",
    }
    write_json(output / "metrics.json", metrics)
    write_json(output / "training_history.json", histories)
    # 全量重训每个方法，保留独立提交文件及可加载模型。
    final_metadata = (
        json.loads((output / "refit.json").read_text())
        if resume and (output / "refit.json").exists()
        else {}
    )
    for name, candidate in candidates.items():
        if name in final_metadata:
            LOGGER.info("复用已完成的全量模型与提交：%s", name)
            continue
        LOGGER.info("全量重训 %s", name)
        start = time.perf_counter()
        if name in {"logistic_regression", "linear_svm"}:
            model = build_pipeline(name, config["baseline"], seed)
            model.set_params(classifier__C=candidate["best_C"])
            model.fit(train.text, train.target)
            scores = decision_scores(model, test.text)
            joblib.dump(model, output / f"{name}_final.joblib")
        elif name == "deberta":
            model, tokenizer, _, stats = train_transformer(
                train.text.tolist(),
                train.target,
                config["transformer"],
                seed,
                fixed_epochs=candidate["training"]["best_epoch"],
            )
            scores = predict_transformer(
                model, tokenizer, test.text.tolist(), config["transformer"]
            )
            save_transformer(output / "deberta_final", model, tokenizer, config["transformer"])
        else:
            model, vocabulary, _, stats = train_textcnn(
                train.text.tolist(),
                train.target,
                config["neural"],
                seed,
                fixed_epochs=candidate["training"]["best_epoch"],
            )
            scores = predict_textcnn(model, vocabulary, test.text.tolist(), config["neural"])
            save_textcnn(output / "textcnn_final.pt", model, vocabulary, config["neural"])
        submission = pd.DataFrame(
            {"id": test.id, "target": (scores >= candidate["threshold"]).astype(int)}
        )
        validate_submission(submission, test)
        submission.to_csv(output / f"submission_{name}.csv", index=False)
        if name == winner:
            submission.to_csv(output / "submission.csv", index=False)
        final_metadata[name] = {
            "refit_seconds": time.perf_counter() - start,
            "positive_rate": float(submission.target.mean()),
        }
        write_json(output / "refit.json", final_metadata)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    write_json(output / "refit.json", final_metadata)
    LOGGER.info("NMF 主题分析")
    analyze_topics(train, config["topics"], seed, output)
    packages = ["numpy", "pandas", "scikit-learn", "torch", "transformers", "plotly", "matplotlib"]
    environment = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in packages
            if importlib.util.find_spec(name.replace("-", "_")) is not None
            or name == "scikit-learn"
        },
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "data_sha256": {
            name: sha256(Path(config["data_dir"]) / name)
            for name in ["train.csv", "test.csv", "sample_submission.csv"]
        },
    }
    write_json(output / "environment.json", environment)
    from disaster_tweets.reporting import build_report

    build_report(config)
    LOGGER.info(
        "完成：%s；留出 F1 %.4f；报告 %s/index.html",
        winner,
        candidates[winner]["holdout"]["f1"],
        report,
    )
    return metrics


def validate_submission(submission, test):
    if list(submission.columns) != ["id", "target"] or len(submission) != len(test):
        raise ValueError("提交格式错误")
    if not submission.id.equals(test.id) or not set(submission.target.unique()).issubset({0, 1}):
        raise ValueError("提交 ID 顺序或预测标签错误")

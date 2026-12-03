"""词级与字符级 TF-IDF：逻辑回归和线性支持向量机。"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from disaster_tweets.data import normalize_text


def build_pipeline(name, config, seed):
    # 向量器置于 Pipeline 内，每个 CV 训练折分别学习词表与 IDF。
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    preprocessor=normalize_text,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                    max_features=config["word_features"],
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    preprocessor=normalize_text,
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=3,
                    sublinear_tf=True,
                    max_features=config["char_features"],
                ),
            ),
        ]
    )
    if name == "logistic_regression":
        classifier = LogisticRegression(max_iter=2000, solver="liblinear", random_state=seed)
    elif name == "linear_svm":
        classifier = LinearSVC(dual="auto", random_state=seed, max_iter=5000)
    else:
        raise ValueError(f"未知模型：{name}")
    return Pipeline([("features", features), ("classifier", classifier)])


def tune_baseline(name, texts, labels, groups, config, seed):
    search = GridSearchCV(
        build_pipeline(name, config, seed),
        {"classifier__C": config["c_values"]},
        scoring="f1",
        cv=StratifiedGroupKFold(config["cv_folds"], shuffle=True, random_state=seed),
        n_jobs=2,
        refit=True,
        return_train_score=False,
    )
    search.fit(texts, labels, groups=groups)
    summary = [
        {"C": float(params["classifier__C"]), "mean_f1": float(mean), "std_f1": float(std)}
        for params, mean, std in zip(
            search.cv_results_["params"],
            search.cv_results_["mean_test_score"],
            search.cv_results_["std_test_score"],
            strict=True,
        )
    ]
    return search.best_estimator_, summary, float(search.best_params_["classifier__C"])


def decision_scores(model, texts):
    # SVM 输出间隔分数，不能解读为概率；LR 输出正类概率。
    if hasattr(model, "predict_proba"):
        return model.predict_proba(texts)[:, 1]
    return model.decision_function(texts)

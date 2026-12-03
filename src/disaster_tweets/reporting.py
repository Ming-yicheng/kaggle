"""生成离线交互报告及可导出的 PNG / SVG 科研图表。"""

import html
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns
from plotly.subplots import make_subplots
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_curve

from disaster_tweets.data import load_data

COLORS = ["#087f8c", "#e79a43", "#7765b0", "#d45a68"]
INK, MUTED, BACKGROUND = "#172d3b", "#637986", "#f5f7f8"
NAMES = {
    "logistic_regression": "TF-IDF + Logistic Regression",
    "linear_svm": "TF-IDF + Linear SVM",
    "deberta": "DeBERTa-v3-small",
    "textcnn": "TextCNN",
}


def read_json(path):
    return json.loads(path.read_text())


def style_plotly(fig, title, height=420):
    fig.update_layout(
        title={"text": title, "font": {"size": 19}},
        height=height,
        font={"family": "Inter, Arial, sans-serif", "color": INK, "size": 13},
        paper_bgcolor="white",
        plot_bgcolor="white",
        colorway=COLORS,
        margin={"l": 60, "r": 35, "t": 70, "b": 55},
        legend={"orientation": "h", "y": -0.18},
        hoverlabel={"bgcolor": "white"},
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="#e8eef1", zeroline=False)
    return fig


def save_figure(fig, directory, name):
    fig.savefig(directory / f"{name}.png", dpi=180, bbox_inches="tight", facecolor="white")
    fig.savefig(directory / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def static_figures(train, predictions, metrics, topics, history, output, directory):
    sns.set_theme(style="whitegrid", palette=COLORS)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": INK,
            "text.color": INK,
            "axes.titleweight": "bold",
            "figure.dpi": 120,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), layout="constrained")
    counts = train.target.value_counts().sort_index()
    axes[0, 0].bar(["Not disaster", "Disaster"], counts.values, color=COLORS[:2], width=0.55)
    for x, count in enumerate(counts.values):
        axes[0, 0].text(x, count + 50, f"{count:,}", ha="center", fontweight="bold")
    axes[0, 0].set(title="01  Label balance", ylabel="Tweets", ylim=(0, counts.max() * 1.15))
    for target, color in zip([0, 1], COLORS, strict=False):
        axes[0, 1].hist(
            train.loc[train.target == target, "text"].str.len(),
            bins=35,
            alpha=0.6,
            density=True,
            color=color,
            label=["Not disaster", "Disaster"][target],
        )
    axes[0, 1].set(title="02  Tweet length", xlabel="Characters", ylabel="Density")
    axes[0, 1].legend(frameon=False)
    missing = train[["keyword", "location"]].isna().mean() * 100
    axes[1, 0].barh(missing.index, missing.values, color=COLORS[2], height=0.45)
    axes[1, 0].set(title="03  Missing metadata", xlabel="Missing (%)", xlim=(0, 100))
    keywords = train.keyword.value_counts().head(10).sort_values()
    axes[1, 1].barh(
        [str(x).replace("%20", " ") for x in keywords.index], keywords.values, color=COLORS[0]
    )
    axes[1, 1].set(title="04  Most frequent keywords", xlabel="Tweets")
    save_figure(fig, directory, "data_overview")

    names = list(metrics["models"])
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4.5), layout="constrained")
    for ax, name in zip(np.atleast_1d(axes), names, strict=True):
        cm = confusion_matrix(predictions.target, predictions[f"{name}_prediction"], labels=[0, 1])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Not disaster", "Disaster"],
            yticklabels=["Not disaster", "Disaster"],
            linewidths=3,
            linecolor="white",
            annot_kws={"size": 16},
        )
        ax.set(title=NAMES[name], xlabel="Predicted label", ylabel="True label")
    save_figure(fig, directory, "confusion_matrices")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for i, name in enumerate(names):
        model = metrics["models"][name]
        ci = model["holdout"]["f1_ci95"]
        value = model["holdout"]["f1"]
        axes[0].barh(i, value, color=COLORS[i], height=0.48)
        axes[0].errorbar(value, i, xerr=[[value - ci[0]], [ci[1] - value]], color=INK, capsize=4)
        axes[0].text(max(ci[1], value) + 0.015, i, f"{value:.3f}", va="center", fontweight="bold")
        precision, recall, _ = precision_recall_curve(
            predictions.target, predictions[f"{name}_score"]
        )
        axes[1].plot(recall, precision, color=COLORS[i], label=NAMES[name], linewidth=2)
    axes[0].set(
        yticks=range(len(names)),
        yticklabels=[NAMES[name] for name in names],
        xlim=(0, 1),
        xlabel="Positive-class F1",
        title="Holdout F1 / grouped bootstrap 95% CI",
    )
    axes[1].axhline(
        predictions.target.mean(), color=MUTED, linestyle="--", label="Class prevalence"
    )
    axes[1].set(
        xlim=(0, 1),
        ylim=(0, 1.02),
        xlabel="Recall",
        ylabel="Precision",
        title="Precision-recall curves",
    )
    axes[1].legend(frameon=False, fontsize=9)
    save_figure(fig, directory, "model_comparison")

    count = len(topics["topics"])
    fig, axes = plt.subplots(
        int(np.ceil(count / 2)), 2, figsize=(14, 3.0 * np.ceil(count / 2)), layout="constrained"
    )
    for ax, topic in zip(axes.flat, topics["topics"], strict=False):
        words, weights = topic["words"][:8], topic["word_weights"][:8]
        ax.barh(words[::-1], weights[::-1], color=COLORS[topic["topic"] % len(COLORS)], height=0.65)
        ax.set_title(f"Topic {topic['topic'] + 1:02d}  |  {topic['rows']:,} tweets", loc="left")
        ax.set_xlabel("NMF component weight")
        ax.grid(axis="y", visible=False)
    for ax in list(axes.flat)[count:]:
        ax.set_visible(False)
    save_figure(fig, directory, "nmf_topics")

    if history:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
        for i, (name, records) in enumerate(history.items()):
            frame = pd.DataFrame(records)
            axes[0].plot(
                frame.epoch, frame.train_loss, marker="o", color=COLORS[i], label=NAMES[name]
            )
            axes[1].plot(
                frame.epoch, frame.validation_f1, marker="o", color=COLORS[i], label=NAMES[name]
            )
            epoch = metrics["models"][name]["training"]["best_epoch"]
            axes[1].axvline(epoch, color=COLORS[i], linestyle="--", alpha=0.6)
        axes[0].set(title="GPU model / training loss", xlabel="Epoch", ylabel="Loss")
        axes[1].set(title="Validation F1 / default threshold 0.5", xlabel="Epoch", ylabel="F1")
        for ax in axes:
            ax.legend(frameon=False)
        save_figure(fig, directory, "learning_curves")

    model = joblib.load(output / "logistic_regression_evaluation.joblib")
    feature_names = model.named_steps["features"].get_feature_names_out()
    coefficients = model.named_steps["classifier"].coef_[0]
    # 仅展示词级系数，避免大量字符 n-gram 降低解释可读性。
    word_indexes = np.flatnonzero(np.char.startswith(feature_names.astype(str), "word__"))
    ordered = word_indexes[np.argsort(coefficients[word_indexes])]
    selected = np.concatenate([ordered[:12], ordered[-12:]])
    fig, ax = plt.subplots(figsize=(10, 8), layout="constrained")
    ax.barh(
        [feature_names[i].removeprefix("word__") for i in selected],
        coefficients[selected],
        color=[COLORS[0] if coefficients[i] < 0 else COLORS[1] for i in selected],
    )
    ax.axvline(0, color=INK, linewidth=1)
    ax.set(
        title="Logistic regression / strongest word associations", xlabel="Coefficient (not causal)"
    )
    save_figure(fig, directory, "word_coefficients")


def build_report(config):
    output, report = Path(config["output_dir"]), Path(config["report_dir"])
    directory = report / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    train, _, _ = load_data(config["data_dir"])
    audit, metrics, topics = (
        read_json(output / filename)
        for filename in ["data_audit.json", "metrics.json", "topics.json"]
    )
    history = read_json(output / "training_history.json")
    predictions = pd.read_csv(output / "holdout_predictions.csv")
    assignments = pd.read_csv(output / "topic_assignments.csv")
    static_figures(train, predictions, metrics, topics, history, output, directory)
    winner = metrics["selected_model"]
    selected = metrics["models"][winner]

    fig = make_subplots(rows=1, cols=2, subplot_titles=("Class balance", "Tweet length by class"))
    counts = train.target.value_counts().sort_index()
    fig.add_trace(
        go.Bar(
            x=["Not disaster", "Disaster"],
            y=counts.values,
            marker_color=COLORS[:2],
            text=counts.values,
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    for target in [0, 1]:
        fig.add_trace(
            go.Histogram(
                x=train.loc[train.target == target, "text"].str.len(),
                nbinsx=35,
                histnorm="probability density",
                opacity=0.65,
                name=["Not disaster", "Disaster"][target],
                marker_color=COLORS[target],
            ),
            row=1,
            col=2,
        )
    style_plotly(fig, "01 / 数据分布")
    fig.update_layout(barmode="overlay")
    overview_html = fig.to_html(
        full_html=False, include_plotlyjs=True, config={"displaylogo": False, "responsive": True}
    )

    fig = go.Figure()
    for i, (name, model) in enumerate(metrics["models"].items()):
        for partition, marker in [("validation", "circle-open"), ("holdout", "circle")]:
            ci = model["holdout"]["f1_ci95"] if partition == "holdout" else None
            fig.add_trace(
                go.Scatter(
                    x=[model[partition]["f1"]],
                    y=[NAMES[name]],
                    mode="markers",
                    name=f"{NAMES[name]} / {partition}",
                    marker={"color": COLORS[i], "size": 15, "symbol": marker},
                    error_x={
                        "type": "data",
                        "symmetric": False,
                        "array": [ci[1] - model[partition]["f1"]],
                        "arrayminus": [model[partition]["f1"] - ci[0]],
                    }
                    if ci
                    else None,
                    hovertemplate="%{y}<br>F1: %{x:.4f}<extra>" + partition + "</extra>",
                )
            )
    style_plotly(fig, "02 / 模型表现 · 空心为验证集，实心为留出集", 390)
    fig.update_layout(showlegend=False)
    fig.update_xaxes(range=[0.55, 1.0], title="Positive-class F1")
    comparison_html = fig.to_html(
        full_html=False, include_plotlyjs=False, config={"displaylogo": False}
    )

    fig = go.Figure()
    palette = [
        "#087f8c",
        "#e79a43",
        "#7765b0",
        "#d45a68",
        "#55a98e",
        "#547da8",
        "#bb8639",
        "#9b6b87",
    ]
    for topic in sorted(assignments.topic.unique()):
        subset = assignments[assignments.topic == topic]
        hover_text = [html.escape(str(text)[:180]) for text in subset.text]
        fig.add_trace(
            go.Scattergl(
                x=subset.svd_x,
                y=subset.svd_y,
                mode="markers",
                marker={"size": 5, "opacity": 0.5, "color": palette[int(topic) % len(palette)]},
                name=f"Topic {int(topic) + 1:02d}" if topic >= 0 else "Unassigned",
                text=hover_text,
                hovertemplate="%{text}<extra>%{fullData.name}</extra>",
            )
        )
    variance = sum(topics["svd_explained_variance_ratio"]) * 100
    style_plotly(fig, f"03 / 主题空间 · 二维 SVD 解释方差 {variance:.1f}%", 540)
    fig.update_xaxes(title="SVD 1")
    fig.update_yaxes(title="SVD 2")
    map_html = fig.to_html(full_html=False, include_plotlyjs=False, config={"displaylogo": False})

    rows = []
    for name, model in metrics["models"].items():
        score = model["holdout"]
        ci = score["f1_ci95"]
        rows.append(
            {
                "方法": NAMES[name] + (" ★" if name == winner else ""),
                "验证 F1": f"{model['validation']['f1']:.4f}",
                "留出 F1": f"{score['f1']:.4f}",
                "95% CI": f"[{ci[0]:.3f}, {ci[1]:.3f}]",
                "Precision": f"{score['precision']:.4f}",
                "Recall": f"{score['recall']:.4f}",
                "Accuracy": f"{score['accuracy']:.4f}",
                "AP": f"{score['average_precision']:.4f}",
                "训练秒数¹": f"{model['fit_seconds']:.1f}",
            }
        )
    table = pd.DataFrame(rows).to_html(index=False, escape=True, border=0, classes="metrics")
    pd.DataFrame(rows).to_csv(report / "model_comparison.csv", index=False)

    error_frame = predictions[predictions.target != predictions[f"{winner}_prediction"]].copy()
    error_frame["距离阈值"] = abs(error_frame[f"{winner}_score"] - selected["threshold"])
    error_frame["错误类型"] = np.where(error_frame.target == 0, "误报 FP", "漏报 FN")
    error_frame.sort_values("距离阈值", ascending=False, inplace=True)
    error_frame.to_csv(output / "error_analysis.csv", index=False)
    errors_html = (
        error_frame[["id", "错误类型", "text"]]
        .head(20)
        .to_html(
            index=False,
            escape=True,
            border=0,
            classes="errors",
        )
    )
    keyword_frame = predictions.merge(train[["id", "keyword"]], on="id", how="left")
    slices = []
    for keyword, subset in keyword_frame.groupby("keyword"):
        if len(subset) >= 10:
            slices.append(
                {
                    "keyword": keyword,
                    "rows": len(subset),
                    "f1": f1_score(subset.target, subset[f"{winner}_prediction"], zero_division=0),
                }
            )
    pd.DataFrame(slices).sort_values("f1").to_csv(output / "keyword_slices.csv", index=False)

    cards = []
    for topic in topics["topics"]:
        rate = topic["disaster_rate"]
        rate_text = f"{rate:.1%}" if rate is not None else "无样本"
        examples = "".join(
            f"<li>{html.escape(example['text'])}</li>" for example in topic["examples"][:2]
        )
        cards.append(f"""<article class="topic"><span class="eyebrow">TOPIC {topic["topic"] + 1:02d}</span>
<h3>{html.escape(" · ".join(topic["words"][:3]))}</h3>
<p>{topic["rows"]:,} 条 · 灾难标签占比 {rate_text}</p>
<div class="chips">{"".join("<span>" + html.escape(word) + "</span>" for word in topic["words"][3:8])}</div>
<details><summary>查看代表推文</summary><ul>{examples}</ul></details></article>""")
    split_cards = "".join(
        f"<div><b>{details['rows']:,}</b><span>{name} · 正类 {details['positive_rate']:.1%}</span></div>"
        for name, details in audit["splits"].items()
    )
    gpu_stats = next(
        (model["training"] for model in metrics["models"].values() if "training" in model), {}
    )
    gpu_text = (
        f"{gpu_stats.get('gpu', 'CPU')} · 峰值张量显存 {gpu_stats.get('peak_memory_mb', 0):.0f} MB · "
        f"参数 {gpu_stats.get('parameters', 0) / 1e6:.1f}M · BF16 {gpu_stats.get('amp_bfloat16', False)}"
    )
    learning_html = (
        "<img src='figures/learning_curves.svg' alt='训练损失与验证 F1'>" if history else ""
    )
    document = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Disaster Signals / 灾难推文实验报告</title><style>{CSS}</style></head><body>
<header><div class="wrap"><div class="eyebrow">NLP RESEARCH NOTE / 001</div>
<h1>Disaster <em>Signals.</em></h1><p class="subtitle">从稀疏词频到预训练语言模型，理解推文中的真实灾难信号。</p>
<div class="badges"><span>SUPERVISED × {len(metrics["models"])}</span><span>UNSUPERVISED / NMF</span><span>GROUP-AWARE EVALUATION</span></div>
</div></header><nav><div class="wrap"><a href="#overview">数据审计</a><a href="#models">监督学习</a><a href="#topics">无监督分析</a><a href="#errors">错误分析</a><a href="#reproduce">复现与限制</a></div></nav>
<main class="wrap"><div class="kpis">
<article><span>带标签训练数据</span><strong>{len(train):,}</strong><small>测试数据 {audit["test_rows"]:,} 条</small></article>
<article><span>正类占比</span><strong>{audit["positive_rate"]:.1%}</strong><small>target = 1 表示真实灾难</small></article>
<article><span>选定模型 · 留出 F1</span><strong>{selected["holdout"]["f1"]:.4f}</strong><small>{NAMES[winner]}</small></article>
<article><span>无监督主题</span><strong>{topics["n_topics"]:02d}</strong><small>仅使用训练文本拟合</small></article></div>
<section id="overview"><div class="section-label">01 / THE DATA</div><h2>先检查数据，再讨论模型。</h2>
<p>以推文正文作为监督特征。keyword、location 仅用于数据审计与切片分析；location 缺失率为
{audit["missing_rate"]["train"]["location"]:.1%}。保留否定词和话题词，不进行激进词干化。</p>
<div class="panel">{overview_html}</div>
<div class="callout">规范化后有 <b>{audit["normalized_duplicate_extra_rows"]}</b> 条额外重复记录、
<b>{audit["conflicting_text_groups"]}</b> 组相同文本对应冲突标签。保留原始标签，并按文本分组切分，分区间重复组交集为 0。
训练与 Kaggle 测试文本有 <b>{audit["train_test_overlapping_text_groups"]}</b> 个规范化分组重合；提交时仍使用模型预测。</div>
<div class="split-grid">{split_cards}</div></section>
<section id="models"><div class="section-label">02 / SUPERVISED LEARNING</div><h2>简洁基线与预训练模型，同一评估协议。</h2>
<p>词级 1–2 gram 与字符级 3–5 gram TF-IDF 分别组合逻辑回归、线性 SVM。
训练分区内的分组交叉验证选择 C；每折独立拟合词表与 IDF。GPU 模型以验证 F1 早停，
再使用验证集选择决策阈值。最终模型根据验证 F1 选定，留出集只用于一次最终评估。</p>
<div class="panel">{comparison_html}</div><div class="table-wrap">{table}</div>
<p class="caption">★ 表示验证集选中模型。F1 为灾难正类 F1；AP 为平均精确率。95% CI 来自 500 次文本组 bootstrap，
仅反映本次固定模型的留出样本不确定性。¹ 基线时间包含 C 搜索；GPU 时间包含加载、训练与保存，不能直接视为等预算速度排名。</p>
<div class="panel image"><img src="figures/model_comparison.svg" alt="模型 F1 置信区间与 PR 曲线"></div>
<div class="panel image"><img src="figures/confusion_matrices.svg" alt="各模型留出集混淆矩阵"></div>
<div class="callout">GPU 实测：{html.escape(gpu_text)}。显存为 PyTorch 峰值已分配张量，不包括桌面、驱动和缓存保留空间。</div>
<div class="panel image">{learning_html}</div>
<div class="panel image"><img src="figures/word_coefficients.svg" alt="逻辑回归词级系数"></div>
<p class="caption">词系数表示当前线性模型中的条件关联，受相关特征与正则化影响，不代表因果关系。</p></section>
<section id="topics"><div class="section-label">03 / UNSUPERVISED LEARNING</div><h2>不看标签，推文在谈什么？</h2>
<p>在全部训练文本上独立拟合 TF-IDF＋NMF，提取 {topics["n_topics"]} 个非负主题。
每条文本按最大主题权重分配；零权重文本归入未分配（{topics["unassigned_rows"]} 条）。
标签占比仅在拟合后计算，主题结果不进入监督模型或模型选择。</p><div class="topic-grid">{"".join(cards)}</div>
<div class="panel">{map_html}</div><p class="caption">可点击图例筛选，悬停查看文本。二维投影只保留少量方差信息；
主题权重占比也不是类别概率。主题不等同于灾难/非灾难类别。</p>
<div class="panel image"><img src="figures/nmf_topics.svg" alt="NMF 主题关键词及权重"></div></section>
<section id="errors"><div class="section-label">04 / ERROR ANALYSIS</div><h2>分数之外，检查误报与漏报。</h2>
<p>选定模型在留出集上共错分 {len(error_frame)} 条。下表展示距离决策阈值最远的 20 条错分文本，便于检查隐喻、
新闻转述、缺失上下文和标签歧义。间隔或概率分数不等于校准后的可信度。</p><div class="table-wrap">{errors_html}</div>
<p class="caption">完整错误样本、冲突标签及不少于 10 条样本的 keyword 切片已输出到 artifacts。
切片样本较少，避免据此进行额外留出集调参。</p></section>
<section id="reproduce"><div class="section-label">05 / REPRODUCIBILITY</div><h2>可复现，也保留结论边界。</h2>
<ol><li>原始数据固定到公开镜像的 Git 提交，并保存 SHA-256。可替换为官方 Kaggle ZIP；适用原竞赛规则。</li>
<li>随机种子 {config["seed"]}；保存分组、超参数、模型、阈值、环境及逐条预测。CUDA 跨版本可能存在数值差异。</li>
<li>全量重训使用已选 C 或训练轮数，并沿用验证集阈值。重训会改变分数分布；本报告指标对应独立留出评估模型。</li>
<li>Kaggle 测试集没有公开标签，本地留出 F1 不能视为排行榜成绩。submission.csv 尚未提交。</li>
<li>这是单次随机分组评估；事件近重复、事件背景与时间漂移仍可能影响泛化。NMF 主题数预设，未作最优性声明。</li></ol>
<div class="code">disaster-tweets run --config configs/default.yaml<br>disaster-tweets predict --text "Wildfire is spreading near the town" --device cuda</div>
<p>图表同时提供 <a href="figures/model_comparison.png">PNG</a> 与 <a href="figures/model_comparison.svg">SVG</a>；
<a href="model_comparison.csv">下载指标表 CSV</a>。报告内交互图的 JavaScript 已嵌入，可离线打开。</p>
<p class="sources">参考：<a href="https://www.kaggle.com/competitions/nlp-getting-started">Kaggle 竞赛</a> ·
<a href="https://huggingface.co/microsoft/deberta-v3-small">DeBERTa-v3-small 模型卡</a> ·
<a href="https://scikit-learn.org/stable/modules/decomposition.html#nmf">scikit-learn NMF</a></p></section>
</main><footer class="wrap">DISASTER SIGNALS · Reproducible NLP on a single GPU</footer></body></html>"""
    (report / "index.html").write_text(document, encoding="utf-8")


CSS = """
:root{--ink:#172d3b;--muted:#637986;--teal:#087f8c;--line:#e2e9ec;--bg:#f5f7f8}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:80px}body{margin:0;color:var(--ink);background:var(--bg);font:15px/1.85 Inter,-apple-system,BlinkMacSystemFont,'Segoe UI','Microsoft YaHei',sans-serif}.wrap{max-width:1240px;margin:auto;padding:0 40px}header{background:#132d3b;color:white;padding:64px 0 60px;border-bottom:5px solid #dba663}header h1{font-size:76px;letter-spacing:-4px;line-height:1.08;margin:22px 0;font-weight:750}header em{font-family:Georgia,serif;font-weight:400;color:#74c8c8}.eyebrow,.section-label{font-size:11px;font-weight:750;letter-spacing:2px}.eyebrow{color:#89bdc5}.subtitle{font-size:18px;color:#bed0d8;margin-bottom:28px}.badges{display:flex;gap:10px;flex-wrap:wrap}.badges span{font-size:10px;letter-spacing:1px;padding:6px 12px;border:1px solid #47606b;border-radius:4px}nav{position:sticky;top:0;background:#ffffffed;backdrop-filter:blur(12px);border-bottom:1px solid var(--line);z-index:10}nav .wrap{display:flex;gap:30px}nav a{color:var(--muted);font-size:13px;text-decoration:none;padding:15px 0}nav a:hover{color:var(--teal)}main{padding-bottom:20px!important}.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:18px;margin:32px 0 56px}.kpis article{background:white;border:1px solid var(--line);padding:22px 24px;border-radius:10px}.kpis span,.kpis small{display:block;color:var(--muted);font-size:12px}.kpis strong{font-size:38px;letter-spacing:-1px;display:block;line-height:1.5}.kpis article:nth-child(3){border-top:3px solid var(--teal)}section{margin:0 0 70px}.section-label{color:var(--teal)}h2{font-size:29px;line-height:1.5;margin:8px 0 16px;letter-spacing:-.6px}p{color:#506875;max-width:1050px}.panel{background:white;border:1px solid var(--line);border-radius:12px;margin:22px 0;overflow:hidden;box-shadow:0 4px 16px #172d3b04}.image{padding:18px}.image:empty{display:none}img{display:block;width:100%;height:auto}.callout{border-left:3px solid var(--teal);background:#e9f2f3;padding:18px 23px;font-size:14px;border-radius:0 8px 8px 0}.split-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;margin:22px 0}.split-grid div{padding:18px;background:white;border:1px solid var(--line);border-radius:8px}.split-grid b{font-size:25px;display:block}.split-grid span{font-size:12px;color:var(--muted)}.table-wrap{overflow-x:auto;background:white;border:1px solid var(--line);border-radius:9px}table{border-collapse:collapse;width:100%;font-size:12px;text-align:left}th{background:#edf2f4;font-weight:650;white-space:nowrap}th,td{padding:13px 15px;border-bottom:1px solid #edf1f3;text-align:left}tr:last-child td{border-bottom:0}tr:hover td{background:#f7fafb}.metrics td{white-space:nowrap}.errors td:last-child{min-width:420px;font-size:13px}.caption{font-size:12px;color:var(--muted);line-height:1.8}.topic-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:18px;margin:24px 0}.topic{background:white;border:1px solid var(--line);border-radius:10px;padding:24px}.topic .eyebrow{color:var(--teal)}h3{margin:8px 0;font-size:19px}.topic p{font-size:12px;margin:8px 0 14px}.chips{display:flex;flex-wrap:wrap;gap:7px}.chips span{background:#edf4f5;color:#397580;font-size:11px;border-radius:4px;padding:3px 8px}details{margin-top:18px;font-size:12px;color:var(--muted)}summary{cursor:pointer}details li{margin-bottom:12px}.code{font-family:monospace;background:#132d3b;color:#c8e4e9;padding:22px;border-radius:8px;font-size:13px;overflow:auto;margin:24px 0}ol{padding-left:22px;color:#506875}ol li{padding:5px 0}a{color:var(--teal)}.sources{font-size:12px}footer{padding-top:24px!important;padding-bottom:35px!important;border-top:1px solid var(--line);font-size:11px;letter-spacing:1px;color:var(--muted)}@media(max-width:800px){.wrap{padding:0 20px}header{padding:45px 0}header h1{font-size:48px;letter-spacing:-2px}.kpis{grid-template-columns:repeat(2,1fr);gap:12px}.kpis article{padding:15px}.kpis strong{font-size:30px}nav .wrap{gap:20px;overflow:auto;white-space:nowrap}h2{font-size:24px}.topic-grid{grid-template-columns:1fr}.split-grid{gap:8px}.split-grid div{padding:10px}.image{padding:5px}}@media print{nav{position:static}.panel,article{break-inside:avoid}header{print-color-adjust:exact}body{background:white}.wrap{padding:0 15px}section{margin-bottom:30px}}
"""

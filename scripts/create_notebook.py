"""生成以现有实验产物为入口的中文讲解 Notebook。"""

from pathlib import Path

import nbformat as nbf

notebook = nbf.v4.new_notebook()
markdown, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
notebook.cells = [
    markdown("""# 灾难推文分类与主题分析

本 Notebook 读取已运行的实验，便于复盘和答辩。核心训练逻辑位于 `src/disaster_tweets/`，
运行 `bash scripts/run.sh` 可重新训练。默认比较逻辑回归、线性 SVM 和 DeBERTa-v3-small。

**研究问题**：推文是否描述真实灾难？评价以灾难正类 F1 为主；NMF 用于描述训练语料中的主题。"""),
    code("""from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Image, HTML

# 同时支持从项目根目录和 notebooks 目录启动。
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'pyproject.toml').exists())
ARTIFACTS = ROOT / 'artifacts'
REPORTS = ROOT / 'reports'
train = pd.read_csv(ROOT / 'data/raw/train.csv')
metrics = json.loads((ARTIFACTS / 'metrics.json').read_text())
audit = json.loads((ARTIFACTS / 'data_audit.json').read_text())
print('项目目录：', ROOT.name)
display(train.head())"""),
    markdown("""## 1. 数据与切分

保留否定词、话题词和标点信息；不使用噪声较大的 location 作为监督特征。
规范化文本作为分组键，重复文本和标签冲突文本都放在同一个分区。
训练分区内分组交叉验证选择线性模型 C；验证集选择神经模型轮数、阈值和最终方法。
独立留出集只用于报告最终指标。"""),
    code("""display(pd.DataFrame(audit['splits']).T)
print('规范化重复的额外行数：', audit['normalized_duplicate_extra_rows'])
print('标签冲突组数：', audit['conflicting_text_groups'])
display(Image(filename=str(REPORTS / 'figures/data_overview.png')))"""),
    markdown("""## 2. 三种监督方法

- **逻辑回归**：词级与字符级 TF-IDF，适合高维稀疏文本，便于解释。
- **线性 SVM**：相同 TF-IDF 特征，最大间隔分类，分数不是概率。
- **DeBERTa-v3-small**：在外部通用语料预训练的模型上微调，保留语境信息；
  采用 BF16、动态填充和梯度累积控制显存。模型共约 142M 参数（含大词表嵌入层）。

验证集选择结果与留出结果分开呈现。置信区间是固定模型上的文本组 bootstrap，不表示多次训练的不确定性。"""),
    code("""display(pd.read_csv(REPORTS / 'model_comparison.csv'))
print('验证集选择：', metrics['selected_model'])
display(Image(filename=str(REPORTS / 'figures/model_comparison.png')))
display(Image(filename=str(REPORTS / 'figures/confusion_matrices.png')))"""),
    markdown("""## 3. 无监督 NMF 主题

仅用全部训练文本拟合 TF-IDF 与 NMF，不输入 target。主题数预设为 8。
拟合后再计算各主题的灾难标签占比，用于理解语料，不能当作监督测试成绩。
主题独立于监督模型，不进入分类特征或模型选择。"""),
    code("""topics = json.loads((ARTIFACTS / 'topics.json').read_text())
display(pd.DataFrame([{'主题': t['topic'] + 1, '关键词': ', '.join(t['words'][:8]),
                       '样本数': t['rows'], '灾难占比': t['disaster_rate']}
                      for t in topics['topics']]))
display(Image(filename=str(REPORTS / 'figures/nmf_topics.png')))"""),
    markdown("""## 4. 错误与模型解释

高分错分样本可揭示隐喻、语境不足和标签歧义。词系数表示统计关联，不代表因果。
查看冲突标签时保留原数据，不根据留出集人工修正标签或继续调参。"""),
    code("""errors = pd.read_csv(ARTIFACTS / 'error_analysis.csv')
display(errors[['id', '错误类型', 'text']].head(12))
display(Image(filename=str(REPORTS / 'figures/word_coefficients.png')))"""),
    markdown("""## 5. 模型加载与提交文件

最终模型使用全部 7,613 条训练数据重新训练，沿用验证集选好的超参数和阈值。
下面使用轻量线性模型演示本地推理；默认不指定 model_name 时使用验证集选定模型。
Kaggle 测试集没有标签，提交文件生成后需自行上传，不能从本地 F1 推断排行榜成绩。"""),
    code("""from disaster_tweets.inference import predict

examples = ['A wildfire is spreading near the town.', 'This song is on fire! Love it.']
scores, labels, name, score_type = predict(ARTIFACTS, examples, model_name='logistic_regression')
display(pd.DataFrame({'text': examples, 'score': scores, 'target': labels}))
submission = pd.read_csv(ARTIFACTS / 'submission.csv')
assert len(submission) == 3263 and set(submission.target) <= {0, 1}
display(submission.head())
print('完整离线交互报告：', (REPORTS / 'index.html').relative_to(ROOT))"""),
    markdown("""## 结论边界

单次随机分组切分仍无法完全消除事件近重复和时间漂移的影响。预训练语料是否与事件存在重合也无法保证。
全量重训后的分数分布可能与验证阶段不同。本次未进行多种子或按时间、事件分组的外部验证。
详细超参数、哈希、软件版本和运行日志分别保存在 artifacts 与 data/raw/manifest.json。"""),
]
notebook.metadata = {
    "kernelspec": {
        "display_name": "Python 3 (disaster-tweets)",
        "language": "python",
        "name": "python3",
    },
    "language_info": {"name": "python", "version": "3.13"},
}
destination = Path(__file__).resolve().parents[1] / "notebooks/01_experiment_walkthrough.ipynb"
nbf.write(notebook, destination)
print(destination)

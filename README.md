# Disaster Signals · 灾难推文分类实验室

围绕 [Kaggle Disaster Tweets](https://www.kaggle.com/competitions/nlp-getting-started) 构建的完整机器学习项目。
判断英文推文是否描述真实灾难（`target=1`），强调简洁高效的方法、可信的评估和可读的分析。

默认比较 **TF-IDF＋逻辑回归、TF-IDF＋线性 SVM、DeBERTa-v3-small 微调**，
使用 **TF-IDF＋NMF** 对训练文本进行无监督主题分析。

## 直接查看成果

- [离线交互实验报告](results/index.html)：数据审计、模型比较、PR 曲线、混淆矩阵、训练曲线、主题地图、错分样本。
- [讲解 Notebook](notebooks/01_experiment_walkthrough.ipynb)：按研究问题、方法、结果和局限组织，可直接复盘。
- [模型指标](results/metrics.json)、[指标表](results/model_comparison.csv)、[可上传的提交文件](results/submission.csv)。
- [可导出图表](results/figures)：每幅图提供 PNG 和 SVG，交互图支持筛选、缩放和悬停。

仓库的 `results/` 保存本次已完成实验的展示快照，克隆后无需训练即可查看。
GitHub 文件页不会执行 HTML 中的脚本；下载仓库后用浏览器打开 `results/index.html` 即可离线交互。
图表轴标签采用英文以保证跨平台字体兼容，解释文字为中文。
Notebook 已保留执行结果；如需重新执行全部单元，请先完成数据下载和实验训练。

![离线实验报告预览](results/report-preview.png)

## 本机实测结果

以下为固定分组切分结果，均使用验证集选好的阈值。**验证集选择 DeBERTa**，再进行一次留出评估。

| 方法 | 验证 F1 | 留出 F1 | 留出 F1 的 95% 区间 | 搜索 / 微调耗时 |
|---|---:|---:|---:|---:|
| TF-IDF＋逻辑回归 | 0.7473 | 0.7482 | [0.7126, 0.7795] | 8.7 秒 |
| TF-IDF＋线性 SVM | 0.7383 | 0.7432 | [0.7043, 0.7759] | 6.2 秒 |
| DeBERTa-v3-small | **0.7880** | **0.7944** | [0.7650, 0.8251] | 121.3 秒 |

DeBERTa 相对逻辑回归的留出 F1 提升约 **4.6 个百分点**。
RTX 5060 Ti 实测 BF16 可用，微调阶段 PyTorch 峰值已分配张量显存约 **2.8 GiB**；
实际显卡占用还包括桌面、驱动和缓存。预训练模型验证 F1 在第 2 轮最佳，因此全量重训使用 2 轮。
表中线性方法包含 C 搜索，DeBERTa 包含模型加载、训练和保存，不应视为严格的等预算速度排名。
这些数值对应本地评估模型，不是 Kaggle 排行榜成绩。

## 环境与运行

从项目根目录执行。已验证的环境为 Linux / Python 3.13 / RTX 5060 Ti 16GB。
首次安装下载 CUDA 运行时及预训练权重，需要数 GB 空间；不需要另行安装系统 CUDA Toolkit。

```bash
# 获取代码（已有本地工作区可跳过）
git clone https://github.com/Ming-yicheng/kaggle.git
cd kaggle

# 创建独立 .venv，安装 CUDA 12.8 版 PyTorch 2.7.1 和项目依赖
bash scripts/setup.sh
source .venv/bin/activate

# 执行真实 CUDA 矩阵运算，检查驱动、设备和编译架构兼容性
disaster-tweets doctor

# 下载数据并运行完整实验
disaster-tweets download
bash scripts/run.sh

# 同配置续跑，跳过已完成的训练阶段
bash scripts/run.sh --resume

# 仅重新生成报告
disaster-tweets report

# 启动 Notebook
make notebook
```

`scripts/setup.sh --locked` 使用 `requirements-lock.txt` 复现本次 Python 3.13 软件版本；
其他 Python 版本建议使用默认安装，由 `pyproject.toml` 解析兼容依赖。可用 `PYTHON_BIN=...` 指定解释器。
CUDA 12.8 版 PyTorch 支持 Blackwell；本项目还会实际测试 CUDA 运算，避免仅检查显卡可见性。

完整实验默认最多微调 4 轮，并按验证集早停；全量重训使用选定轮数。首次运行耗时包括权重下载，
后续模型从 Hugging Face 缓存加载。默认 **不使用复杂集成、超大模型或大规模超参数搜索**。

### 数据来源与校验

数据包含 7,613 条训练样本、3,263 条无标签测试样本。训练列为 `id / keyword / location / text / target`。

默认下载 [UC Berkeley RISE 实验室公开镜像](https://github.com/ucbrise/kaggle-nlp-disasters)，
固定提交为 `9308e052802324fefe986fb3fcf475f85458dca3`。
来源、下载时间、字节数和 SHA-256 保存至 [manifest.json](data/raw/manifest.json)。
镜像哈希用于文件一致性校验，不代表与官方文件经过独立认证；适用原 Kaggle 竞赛规则。
加载时检查行数、必需列、标签、ID 唯一性和提交顺序，并检测已有文件的哈希变化。

也可使用官方文件：

```bash
# 导入从 Kaggle 下载的官方 ZIP；请使用空的数据目录
disaster-tweets download --data-dir data/official --archive /path/to/nlp-getting-started.zip

# 或安装 kaggle CLI 并完成个人账号认证后使用官方接口
python -m pip install kaggle
disaster-tweets download --data-dir data/official --source kaggle
```

使用 `data/official` 时，需要在 YAML 中更改 `data_dir`。不要将账号密钥放入项目。

## 方法与实验设计

### 三种默认监督方法

| 方法 | 表示与训练 | 作用 |
|---|---|---|
| 逻辑回归 | 词级 1–2 gram＋字符级 3–5 gram TF-IDF，L2 正则化 | 秒级强基线、可解释词系数 |
| 线性 SVM | 相同 TF-IDF，最大间隔分类 | 简洁高效的稀疏文本方法 |
| DeBERTa-v3-small | 通用语料预训练编码器，全参数微调 | 使用上下文改善词面歧义 |

线性模型仅搜索 `C∈{0.5, 1, 2}`，训练分区内部进行 3 折分组交叉验证，以正类 F1 选择 C。
向量器在每个训练折单独拟合，防止词表和 IDF 泄漏。

[DeBERTa-v3-small](https://huggingface.co/microsoft/deberta-v3-small) 使用改进的预训练机制及解耦注意力。
“small” 指编码器规模：6 层、44M 主干参数，加上约 98M 词嵌入参数，总量约 142M。
模型权重固定到 `a36c739020e01763fe789b4b85e2df55d6180012`。
采用动态填充、最长 128 token、batch 16、梯度累积 2、BF16 和 AdamW；学习率 `2e-5`，预热比例 10%。
这些设置兼顾单卡显存与训练效率，不依赖分布式框架。

### 数据处理

监督模型只使用 `text`。keyword、location 用于审计与切片分析，避免把高缺失、非标准地点信息直接纳入模型。

- 线性模型：HTML 解码、转小写、统一 URL 与用户引用、简化符号；保留否定词、话题词及 `!/?`。
- 预训练模型：保留大小写、标点和原文词形，仅统一 URL、引用和 HTML 实体，以匹配预训练表示。
- 词表、分词结果和最终阈值均随模型保存；推理复用训练预处理。
- 标签冲突保留原样，输出审计表，不利用留出信息人工修正。

### 评估协议

```text
原始训练数据（7,613）
        │ 规范化正文作为分组键
        ├── 训练分区（约 64%）→ 分组 CV 选 C / 微调参数
        ├── 验证分区（约 16%）→ 早停、决策阈值、选择方法
        └── 独立留出（约 20%）→ 最终评估一次

固定方法与超参数 → 使用全部训练数据重训 → 3,263 条测试预测
```

当前固定切分为 **4,873 / 1,219 / 1,521** 条。规范化后有 688 条额外重复记录、71 组标签冲突；
所有相同规范化文本均位于同一分区，分区之间文本组交集为 0。
这比直接按行随机切分更严格，但不能消除事件级近重复。

主指标为灾难正类 F1，同时报告 Precision、Recall、Accuracy、ROC-AUC、AP。
每种方法仅在验证集上选择使 F1 最大的决策阈值，再用验证 F1 选最终模型。
SVM 输出间隔分数，不能作为概率；神经模型与逻辑回归的概率也未做校准。

留出 F1 的 95% 区间通过 500 次文本组 bootstrap 得到，仅反映固定模型的抽样不确定性。
默认轮数和阈值都使用同一验证分区选择，存在验证集选择偏差；独立留出用于检查最终效果。
模型选择一旦完成，不再根据留出结果更改超参数或拼装集成。

### 无监督分析：NMF

在全部训练正文上独立拟合 TF-IDF＋8 主题 NMF，不输入 `target`：

1. 移除英文停用词、URL/用户占位符，使用词级 1–2 gram。
2. NMF 将文档分解为非负主题权重与主题关键词。
3. 每条文本归入最大权重主题；零权重文档标记为未分配。
4. 拟合后展示关键词、代表推文和主题的灾难标签占比。
5. 使用二维 TruncatedSVD 绘制可交互语料地图，并注明解释方差。

NMF 是描述性分析，不进入监督特征或模型选择。主题数为预设值，没有“最优主题数”的声明。
主题可能对应事件、报道格式或词汇风格，不能直接解释为灾难分类结果。

## 推理与提交

```bash
# 使用验证集选定的全量模型；GPU 模型建议显式指定 cuda
disaster-tweets predict --text "A wildfire is spreading near the town." --device cuda

# CPU 上使用轻量逻辑回归
disaster-tweets predict --model logistic_regression --text "What a lovely day!"

# 批量预测，输入 CSV 至少包含非空 text 列
disaster-tweets predict --input tweets.csv --output predictions.csv --device cuda
```

输出保留原列，并附加 `score / target / model / score_type`。
最终推理使用 `*_final` 模型；`*_evaluation` 仅由训练分区拟合，用于复现本地指标。
全量重训沿用验证集阈值，分数分布可能随重训变化，因此报告中的本地指标不等于最终重训模型的外部指标。

`artifacts/submission.csv` 由验证集选定方法生成，另有每种方法的独立提交文件。
程序检查列名严格为 `id,target`、3,263 行、标签为 0/1，且 ID 顺序与原测试集一致。
项目不自动上传；**本地留出 F1 不代表 Kaggle 排行榜成绩**。

## 调整配置与可选实验

所有参数集中在 [configs/default.yaml](configs/default.yaml)。新实验请同时更改 `output_dir` 与 `report_dir`，
已有实验目录会拒绝覆盖；`--resume` 只允许完全相同配置和数据哈希，复用已完成的训练阶段。

```bash
# 复制配置，设置独立输出目录，修改必要参数后运行
cp configs/default.yaml configs/experiment.yaml
disaster-tweets run --config configs/experiment.yaml

# 在新配置中设置 gpu_model: textcnn，可运行从零训练的卷积网络对照
# 设置 gpu_model: none，可只运行两个线性基线（不需要 GPU）
```

TextCNN 为可选实现，使用随机初始化嵌入、多尺度卷积、掩码最大池化、Dropout 与早停；
它不属于默认已比较结果。为保证简单，不将其与预训练模型组合。

## 代码结构与产物

```text
configs/default.yaml              参数、随机种子与输出路径
src/disaster_tweets/
  data.py                         下载、哈希、预处理与分组切分
  baselines.py                    TF-IDF、分组交叉验证与线性方法
  transformer.py                  DeBERTa 微调、动态填充与保存加载
  neural.py                       可选 TextCNN、随机种子与 GPU 工具
  metrics.py                      阈值选择、统一指标和分组置信区间
  analysis.py                     数据审计、NMF 与 SVD
  pipeline.py                     实验阶段编排与续跑缓存
  inference.py / cli.py            推理与命令行
  reporting.py                    离线 HTML、PNG、SVG
tests/                            数据泄漏、输入约束、持久化与反向传播检查
notebooks/                        中文实验讲解
scripts/                          安装、启动和 Notebook 生成
data/raw/                         原始 CSV 与来源 manifest
artifacts/                        配置、分组、模型、指标、预测、主题、日志
reports/                          离线 HTML、指标 CSV 与 figures/
results/                          纳入 Git 的实验展示快照（不含模型）
```

重要产物包括 `splits.csv`、`environment.json`、`training_history.json`、`holdout_predictions.csv`、
`error_analysis.csv`、`conflicting_labels.csv`、`keyword_slices.csv`、`topic_assignments.csv` 和 `topics.json`。
`topic_weights.npz` 保存非负主题矩阵，`topics.joblib` 保存变换器，方便后续分析。
仅加载本项目自己生成或可信来源的 joblib 模型。

```bash
make lint
make test
```

测试覆盖重复/冲突文本隔离、输入损坏拒绝、阈值选择、提交 ID 顺序、未知词处理、模型保存加载一致性，
以及小型 DeBERTa 和 TextCNN 的真实前向与反向传播，不需要下载预训练权重。
`python scripts/verify_artifacts.py --device cuda` 还可重新加载每种最终模型，检查全部测试预测与提交文件完全一致。

### 仓库上传范围

上传源码、配置、安装与运行脚本、依赖锁文件、测试、已执行 Notebook，以及 `results/` 中的报告、
PNG / SVG 图表、指标摘要和选定方法的提交文件。`data/raw/manifest.json` 记录原始数据的公开来源与哈希。

`.venv/`、模型权重、joblib 缓存、原始 CSV、运行日志和账号凭据均由 `.gitignore` 排除。
本地重新训练仍输出到 `artifacts/` 与 `reports/`，与版本化的 `results/` 快照分开，克隆后可直接启动新实验。
需要主动更新展示快照时，先完成并检查新实验，再执行 `make export-results`。

## 结论边界

这是单次固定种子的分组实验，不代表多种子平均表现。相似事件、时间漂移和外部预训练语料的潜在重合
仍可能影响泛化；进一步研究可采用事件分组或时间切分。NMF 仅作描述，二维投影不能保留全部语义结构。
本项目不根据 Kaggle 未公开标签计算指标，也不对排行榜分数作承诺。

参考：[竞赛数据说明](https://www.kaggle.com/competitions/nlp-getting-started/data) ·
[DeBERTa-v3-small 模型卡](https://huggingface.co/microsoft/deberta-v3-small) ·
[PyTorch Blackwell / CUDA 12.8 支持](https://pytorch.org/blog/pytorch-2-7/) ·
[scikit-learn NMF](https://scikit-learn.org/stable/modules/decomposition.html#nmf)

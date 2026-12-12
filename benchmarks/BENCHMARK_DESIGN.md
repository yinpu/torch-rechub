# Benchmark 实验设计

把模型放在同一张指标表前，先固定数据版本、训练与测试划分、目标标签、评估样本，并标明各模型的训练预算。下面列出各入口采用的口径。[运行命令](./README.md)

## 全量实验怎样比较模型

同一张表使用相同的数据划分、验证指标和测试候选集。每个模型按验证集选权重，最后对同一测试集评估。多任务模型使用一组权重报告各任务 AUC。种子、批大小、模型特有超参数和数据处理可在对应数据集的训练脚本中查看。[训练脚本](./full_runs/) · [实测结果](./FULL_RESULTS.md)

| 数据集 | 测试对象 | 主要用途 |
| --- | --- | --- |
| MovieLens-1M | 每位用户最后一次交互的电影，从其历史之外的电影库中检索 | 按验证 NDCG@10 选权重，测试时报告用户平均 AUC（GAUC）以及 K=5、10 的 Recall、Hit 和 NDCG |
| MovieLens-1M（序列与生成式） | 同留一法切分；每用户取验证前最近最多 201 条交互组成单条序列（647,619 个训练目标） | 在受控对比脚本中比较 SASRec、HSTU、HLLM 和 TIGER。验证 NDCG@10 选权重，全库过滤历史后报告 GAUC（适用模型）与 K=5、10 的 Hit/Recall/NDCG |
| Amazon-Beauty（序列与生成式） | Amazon 2014 5-core 留一法切分；每用户取验证前最近最多 51 条交互（128,031 个训练目标） | 在稀疏短序列强文本场景下同口径对比 SASRec、HSTU、HLLM 和 TIGER。验证 NDCG@10 选权重，全库 12,101 件商品过滤历史后报告 GAUC（适用模型）与 K=5、10 的 Hit/Recall/NDCG |
| Criteo、Avazu_x1 | 每条广告曝光的点击标签 | 比较 CTR 模型 |
| Amazon Electronics | 每位用户最后一次交互搭配一个采样负例 | 评估 DIN 区分真实交互与采样物品的能力 |
| Census-Income | 每条人口普查记录的收入与婚姻状态 | 比较多任务模型 |
| Ali-CCP、AliExpress-US | 全部测试曝光的点击与购买或转化标签 | 比较点击与转化预测 |

### 序列与生成式推荐的比较范围

两个序列套件均使用 [共享训练与评估代码](./full_runs/_sequence/)。按用户和时间稳定排序，同一时间戳沿用原文件顺序。验证集与测试集各留一个目标，过滤此前所有已见物品，并保留当前目标。`interactions.csv` 中 `train` 标记参与损失的目标，`context` 标记更早的交互及窗口的第一个输入。重新读取 CSV 时按同一规则重新计算切分。

- SASRec、HSTU、HLLM 在各自数据集内共享历史长度、批序、模型宽度、全库交叉熵和训练预算。HLLM 冻结预计算的物品向量，训练投影层和用户编码器。
- TIGER 覆盖相同的训练目标位置，最多读取 20 个历史物品，以语义码交叉熵训练。评估通过前缀树约束的 20 路束搜索近似检索，不计算 GAUC。
- SASRec、HSTU、HLLM 和 TIGER 各用三个种子，MovieLens 训练 10 轮，Beauty 上 TIGER 训练 100 轮、每 10 轮验证一次，SASRec、HSTU 和 HLLM 各训练 50 轮。跨组结果可比较相同测试任务上的效果，不能单独归因于模型结构。
- 端到端 HierarchicalHLLM 用一个种子训练 5 轮，每步 128 条序列共享 512 个采样负例。验证和测试沿用相同的全库过滤规则。

`protocol.yaml` 按模型记录训练精度和各次实验的验证选优结果。`suite.yaml` 和 `suite.md` 汇总各模型实际运行种子的测试均值。

### 指标

MovieLens 每位用户留出一个测试正例，因此相同 K 下的 Recall 与 Hit 数值相同。CTR 任务按全部测试曝光计算 ROC AUC 和适用的 LogLoss。比较不同框架时，还需核对是否使用全库候选、是否过滤已交互物品，以及数据划分、标签阈值和预处理方式。[RecBole 的 Top-K 指标](https://github.com/RUCAIBox/RecBole/blob/master/recbole/evaluator/metrics.py) · [FuxiCTR 的 CTR 指标](https://github.com/reczoo/FuxiCTR/blob/main/fuxictr/metrics.py)

## 仓库小样本如何计算指标

| 任务 | 配置和评估方式 |
| --- | --- |
| [MovieLens 召回](./configs/matching/) | 训练时按用户历史构造候选列表，第一列是正例。评估时留出最后一次交互，用 Annoy 在电影库中检索，计算 Hit、Recall、NDCG、MRR 和 Precision 的 Top-K 指标。报告也记录用户和物品向量的形状。 |
| [Criteo 排序](./configs/ranking/) | `split_ratio` 指定训练集和验证集的占比，其余曝光作为测试集。默认报告 AUC 和 LogLoss，也可以在 `metrics` 中选择 Accuracy 或 MSE。 |
| [Census-Income 多任务](./configs/multitask/) | `cvr_label` 表示收入档位，`ctr_label` 表示是否从未结婚。ESMM 还预测两项标签的乘积 `ctcvr_label`。`AUC_mean` 是可计算的任务 AUC 的算术平均值。 |

## 检查小样本是否退步

单个配置或整组运行时都可以加 `--check-baseline`。每项指标在基线文件中有参考值 `expected` 和容差 `tolerance`。AUC 下降或 LogLoss 上升超过容差时，命令以非零状态退出。[基线文件](./baselines/)

修改模型或预处理后，先在相同设置下重复运行，再依据稳定的指标和波动幅度更新基线。若要为排序实验增加指标，可在 `BINARY_RANKING_METRICS` 中登记一个接收真实标签和预测分数的函数。[指标实现](./metrics.py)

# Benchmarks

在同一份数据上比较多个模型，运行结束后打开 `suite.md` 查看指标。仓库提供全量数据模板，也附带可以直接运行的小样本配置。

## 同一数据集上的模型对比

### MovieLens-1M

每位用户留出最后一部电影作测试。各模型训练 10 轮，按验证集 NDCG@10 选权重，在同一电影库中召回。GAUC 是按用户计算的平均 AUC。每人只有一个测试目标，Recall@K 与 Hit@K 相等。

| 模型 | GAUC | Recall@5 / Hit@5 | Recall@10 / Hit@10 | NDCG@5 | NDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SINE | 0.837437 | 0.106623 | 0.168212 | 0.068642 | 0.088378 |
| STAMP | 0.839963 | 0.095199 | 0.149834 | 0.059889 | 0.077447 |
| GRU4Rec | 0.858918 | 0.090563 | 0.147351 | 0.056654 | 0.074937 |
| ComirecDR | 0.854196 | 0.082781 | 0.131126 | 0.052228 | 0.067701 |
| SASRec | 0.832628 | 0.080629 | 0.126159 | 0.051157 | 0.065777 |
| YoutubeDNN | 0.818883 | 0.058609 | 0.103477 | 0.035582 | 0.049994 |
| MIND | 0.827980 | 0.048510 | 0.084272 | 0.029637 | 0.041174 |
| DSSM | 0.805208 | 0.046854 | 0.083444 | 0.029233 | 0.040895 |
| ComirecSA | 0.834305 | 0.045861 | 0.081291 | 0.027935 | 0.039161 |
| NARM | 0.806611 | 0.039073 | 0.074503 | 0.023360 | 0.034827 |

### Avazu_x1

WideDeep、DeepFM 和 DCN 使用同一训练、验证与测试切分，均训练 2 轮。在全部 8,085,794 条测试曝光上计算点击 AUC 和 LogLoss。AUC 越高越好，LogLoss 越低越好。

| 模型 | AUC ↑ | LogLoss ↓ |
| --- | ---: | ---: |
| WideDeep | 0.758915 | 0.369409 |
| DeepFM | 0.758300 | 0.369325 |
| DCN | 0.759873 | 0.369670 |

其他数据集的模型对照、指标定义和复现命令见[中文 Benchmark 文档](../docs/content/zh/tools/benchmark.mdx)和[全量结果表](./FULL_RESULTS.md)。

## MovieLens-1M 序列与生成式推荐

在同一份留一法时间切分上对比 `SASRec`、`HSTU`、`HLLM`、`TIGER` 与端到端 `HLLM-1B`。完整结果与校验哈希见[全量结果表](./FULL_RESULTS.md#movielens-1m-sequential-and-generative)与[中文 Benchmark 文档](../docs/content/zh/tools/benchmark.mdx#_6-movielens-1m-序列与生成式推荐)；`HLLM` / `TIGER` 的消融与对齐诊断见 [HLLM 复现说明](../docs/content/zh/blog/hllm_reproduction.mdx) 与 [TIGER 复现说明](../docs/content/zh/blog/tiger_reproduction.mdx)。

| 模型 | 训练口径 | GAUC | Recall@5 / Hit@5 | Recall@10 / Hit@10 | NDCG@5 | NDCG@10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| HLLM-1B | 端到端双塔 TinyLlama-1.1B，5 轮（单种子） | 0.931206 | 0.177483 | 0.261921 | 0.117850 | 0.145131 |
| HSTU | 32 维 / 2 层，10 轮（3 种子均值） | 0.927525 | 0.175773 | 0.256291 | 0.117937 | 0.143949 |
| HLLM | 32 维 / 2 层，可训练语义初始化，10 轮（3 种子均值） | 0.927540 | 0.164073 | 0.242329 | 0.110496 | 0.135710 |
| SASRec | 32 维 / 2 层，10 轮（3 种子均值） | 0.924747 | 0.163135 | 0.239680 | 0.110517 | 0.135133 |
| TIGER | 论文 T5（128 维 / 4+4 层，`init=0.1`），10 轮（3 种子均值） | — | 0.162141 | 0.236976 | 0.109576 | 0.133655 |

```bash
python -m benchmarks.full movielens_sequence --data /path/to/ml-1m/ratings.dat --device cuda:0
```

上述模型共享同一份时间切分。每位用户的最后两次交互分别作为验证和测试目标。训练沿用 [PR #296](https://github.com/datawhalechina/torch-rechub/pull/296) 的每用户一条序列，从剩余交互中保留最近最多 201 条，用最多 200 个输入位置逐位置预测下一件物品（共 647,619 个训练目标）。验证和测试默认提供最近最多 200 个历史物品。时间戳用于确定顺序，同秒交互保留原始文件顺序。`SASRec`、`HSTU` 与缓存模式 `HLLM` 在三个相同的随机种子（`2022 / 2023 / 2024`）下共享样本顺序、全词表交叉熵、优化器和训练轮数，每次按验证 NDCG@10 选权重。

评估时从全库中排除目标之前的所有已见物品，保留当前目标，包括重复交互。输出目录中的 `interactions.csv` 包含物品、用户、时间戳和切分标签，也可以直接通过 `--data` 复用。`context` 包含训练窗口的第一个输入及更早的交互，`train` 标记参与 next-item 损失的目标。`protocol.yaml` 记录各随机种子的训练参数、选中的轮次和测试指标。`suite.md` 和 `suite.yaml` 记录三个种子的测试均值。

`HLLM` 和 `TIGER` 也可以在同一切分上评估。`--item-artifacts` 指向包含 `movie_id_map.json` 的目录，映射值从 1 开始，按原始电影 ID 升序排列。`HLLM` 读取 `item_embeddings.pt` 中按映射排列的文本向量，补位为第 0 行。`TIGER` 读取 `semantic_ids.json`，每个映射编号对应唯一且等长的语义 ID。`TIGER` 需要 `generative` 依赖。

```bash
python -m benchmarks.full movielens_sequence --data /path/to/ml-1m/ratings.dat \
  --models SASRec HSTU HLLM TIGER --item-artifacts /path/to/movie-artifacts --device cuda:0
```

缓存模式 `HLLM` 使用文本向量初始化物品表并保持物品向量可训练（`freeze_item_embeddings=False`），学习到 32 维的投影和用户序列编码器，沿用全库物品交叉熵。`TIGER` 采用与论文对齐的 T5 编解码器（`d_model=128, d_kv=64, d_ff=1024, 4+4 层, 6 头, initializer_factor=0.1`），以 2,000 哈希分桶的用户 token 拼接最近 20 个历史物品语义码作为输入，每轮覆盖同一训练窗口内的全部 647,619 个有效目标，以 `AdamW(lr=3e-3, batch_size=256)` 与 5% 预热余弦退火优化语义 token 交叉熵，并用 20 路前缀树受限 beam search 评估。搜索时只保留能到达合法候选电影的前缀。报告的 TIGER 指标是 Hit 和 NDCG，GAUC 需要全库分数。

### HLLM-1B 端到端训练

`HLLM-1B` 复用统一的 `HLLMModel.from_backbones(...)` 与 `HLLMTrainer` 接口，在端到端层次化模式下联合微调 Item LLM 与 User LLM。安装 `benchmark` 和 `generative` 依赖后，从仓库根目录运行。`--data` 可传入已有的 `interactions.csv` 或原始 `ratings.dat`，`--movies` 指向同一份 MovieLens-1M 的 `movies.dat`。输出目录须为新目录。

```bash
python -m benchmarks.full movielens_sequence --models HLLM-1B \
  --data /path/to/interactions.csv --movies /path/to/ml-1m/movies.dat \
  --output outputs/ml1m_hllm_1b --device cuda:0 --offload-optimizer
```

Item LLM 和 User LLM 都从 TinyLlama-1.1B 3T 初始化并联合微调。默认用种子 2022，参考官方 Books-512 设置训练 5 轮，每步 128 条用户序列和 512 个采样负例。数据切分、200 条历史窗口、全库过滤和验证选权重沿用上面的 MovieLens benchmark。训练进度和权重放在 `HLLM-1B/2022/`，测试结果写入输出目录的 `suite.yaml` 和 `suite.md`。需要调整微批大小等训练参数时，可用 `python -m benchmarks.full_runs.movielens_sequence.hllm_1b --help` 查看独立入口。 [官方 Books-512 脚本](https://github.com/bytedance/HLLM/blob/864f17221c04a2d3082d9a072df00616bc7e6dab/reproduce/HLLM-Books-neg512.sh)

`--offload-optimizer` 在 GPU 上以 BF16 做前向和反传，将 FP32 AdamW 移到 CPU，并在输出目录用临时文件存放二阶动量。该模式需要支持 BF16 的 CUDA 卡，每个进程训练时约需 15 GiB 主存保存 FP32 主权重和一阶动量，另需约 8 GiB 临时磁盘空间。显存充足的单卡可省略该参数，让 AdamW 在 GPU 上更新。

多卡通过 `torchrun` 启动，每个进程使用一张卡。

```bash
torchrun --standalone --nproc-per-node=2 -m benchmarks.full movielens_sequence \
  --models HLLM-1B --data /path/to/interactions.csv --movies /path/to/ml-1m/movies.dat \
  --output outputs/ml1m_hllm_1b_multi --device cuda
```

多卡按用户拆分每个全局批次，同一次更新仍共享 512 个负例。每张卡有一份完整模型和梯度，GPU AdamW 模式也在各卡保留一份优化器状态。加 `--offload-optimizer` 时，主存和临时文件按进程分配。验证、测试和保存结果由 rank 0 负责。

## 用自己的数据比较模型

从仓库根目录运行。先按设备安装 PyTorch，再安装实验依赖。Criteo 和 AliExpress 的全量模板使用 PyArrow，需要加上 `--extra bigdata`。

```bash
uv sync --extra benchmark --extra bigdata
```

以 Criteo 为例，CSV 首行包含点击标签 `label`、数值字段 `I1` 至 `I13` 和类别字段 `C1` 至 `C26`。在 `benchmarks/configs/full.yaml` 中编辑对应段落：

```yaml
criteo:
  path: data/criteo/criteo.csv
  models: [WideDeep, DeepFM]
  epochs: 2
```

激活项目虚拟环境后运行：

```bash
python -m benchmarks.full criteo --device cuda:0
```

默认报告位于 `benchmark_results/full/criteo/suite.md`。`suite.yaml` 保留原始指标和运行环境。此例按配置顺序训练两个排序模型，各自恢复验证点击 AUC 最高的权重，再评估同一测试集。省略 `epochs` 会沿用模板原有的轮数。临时换模型、轮数或输出目录也可以直接传 `--models`、`--epochs`、`--output`。[全量配置](./configs/full.yaml) · [数据下载与格式](../docs/content/zh/tools/benchmark.mdx)

## 用自带样本跑通流程

小样本涵盖 MovieLens 召回、Criteo 排序和 Census-Income 多任务。单次运行使用 `runner`，一次比较整组模型使用 `suite`。以下两条命令分别训练一个 DeepFM 和全部三个排序模型：

```bash
python -m benchmarks.runner --config benchmarks/configs/ranking/criteo_deepfm.yaml
python -m benchmarks.suite --configs "benchmarks/configs/ranking/*.yaml" --output benchmark_results/suites/ranking
```

单个配置将 `summary.md` 和 `result.yaml` 写入它的 `output_dir`。整组模型的对比表在 `--output` 指定目录的 `suite.md` 中。运行召回配置前，用 `uv sync --extra benchmark --extra annoy` 安装 Annoy。[小样本配置](./configs/) · [指标与基线检查](./BENCHMARK_DESIGN.md)

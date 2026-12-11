# Full-dataset benchmark results

These experiments used one RTX 5080 (16 GB), PyTorch 2.9.1+cu130 and the Torch-RecHub models at commit `c330c81b`. Each table reports held-out test scores using one validation-selected checkpoint per model. [Data preparation and run commands](../docs/content/tools/benchmark.mdx)

## MovieLens-1M

All 1,000,209 ratings count as interactions. Each user's last movie is held out for testing and the preceding movie for validation. Each of the ten models trains for ten epochs. The checkpoint with the highest validation NDCG@10 then ranks the full catalog of 3,706 movies for 6,040 users.

| Model | GAUC | Recall@5 | Recall@10 | Hit@5 | Hit@10 | NDCG@5 | NDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SINE | 0.837437 | 0.106623 | 0.168212 | 0.106623 | 0.168212 | 0.068642 | 0.088378 |
| STAMP | 0.839963 | 0.095199 | 0.149834 | 0.095199 | 0.149834 | 0.059889 | 0.077447 |
| GRU4Rec | 0.858918 | 0.090563 | 0.147351 | 0.090563 | 0.147351 | 0.056654 | 0.074937 |
| ComirecDR | 0.854196 | 0.082781 | 0.131126 | 0.082781 | 0.131126 | 0.052228 | 0.067701 |
| SASRec | 0.832628 | 0.080629 | 0.126159 | 0.080629 | 0.126159 | 0.051157 | 0.065777 |
| YoutubeDNN | 0.818883 | 0.058609 | 0.103477 | 0.058609 | 0.103477 | 0.035582 | 0.049994 |
| MIND | 0.827980 | 0.048510 | 0.084272 | 0.048510 | 0.084272 | 0.029637 | 0.041174 |
| DSSM | 0.805208 | 0.046854 | 0.083444 | 0.046854 | 0.083444 | 0.029233 | 0.040895 |
| ComirecSA | 0.834305 | 0.045861 | 0.081291 | 0.045861 | 0.081291 | 0.027935 | 0.039161 |
| NARM | 0.806611 | 0.039073 | 0.074503 | 0.039073 | 0.074503 | 0.023360 | 0.034827 |

Each user has one test target, so Recall@K equals Hit@K. NDCG also rewards placing the target nearer the top. GAUC averages AUC across users and gives tied positive–negative pairs half credit. [RecBole metric definitions](https://github.com/RUCAIBox/RecBole/blob/master/recbole/evaluator/metrics.py)

All runs use seed 2022, the 20 most recent interactions and in-batch negatives. NARM, STAMP, SASRec and SINE use only the movie history. The other encoders also use the user ID. Evaluation excludes previously seen movies and retains the current target. MIND and both ComiRec variants use the highest score across four interests for each movie.

STAMP uses `emb_std=0.1` in this benchmark. With the example's 0.002 initialization, weight decay and in-batch training drove every movie's score to zero.

## MovieLens-1M (Sequential and Generative)

This suite compares `SASRec`, `HSTU`, cached-mode `HLLM`, `TIGER`, and end-to-end `HLLM-1B` on the same chronological leave-one-out MovieLens-1M split (1,000,209 interactions, 6,040 users, 3,706 movies; stable sort preserves original file order within equal timestamps). Training keeps one recent sequence per user (up to 201 interactions prior to validation, yielding 647,619 next-item targets across a 200-step window). Evaluation excludes all seen movies prior to the target while retaining the held-out target itself.

- **SASRec / HSTU / HLLM (cached mode)**: 32-dim, 2 layers, 2 heads, dropout 0.2, 200-item history, temperature-scaled (`0.1`) full-catalog cross-entropy, `AdamW(lr=1e-3, weight_decay=1e-5)`, batch size 64, 10 epochs across seeds `2022 / 2023 / 2024` (mean reported below; Tesla T4). `HLLM` initializes item vectors from aligned 384-dim MiniLM embeddings and fine-tunes them (`freeze_item_embeddings=False`) through a 32-dim projection.
- **TIGER**: Paper-aligned T5 (`d_model=128`, `d_kv=64`, `d_ff=1024`, 4+4 layers, 6 heads, dropout 0.1, `initializer_factor=0.1`) over RQ-VAE semantic IDs built from the same MiniLM embeddings, with 2,000 hashed user tokens and 20-item right-padded histories, covering all 647,619 training targets per epoch with `AdamW(lr=3e-3, weight_decay=0.01)` and 5% warmup cosine schedule for 10 epochs (seeds `2022 / 2023 / 2024`, 20-beam trie-constrained search). Individual seed test Hit@10 / NDCG@10: `0.240728 / 0.138353` (2022), `0.237748 / 0.134287` (2023), `0.232450 / 0.128326` (2024).
- **HLLM-1B**: End-to-end dual `TinyLlama-1.1B-intermediate-step-1431k-3T` fine-tuning via `HLLMModel.from_backbones` and `HLLMTrainer` for 5 epochs (128 sequences and 512 sampled negatives per step, `lr=1e-4`, seed `2022`).

| Model | Setting | GAUC | Recall@5 / Hit@5 | Recall@10 / Hit@10 | NDCG@5 | NDCG@10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| HLLM-1B | End-to-end dual TinyLlama-1.1B, 5 ep (seed 2022) | 0.931206 | 0.177483 | 0.261921 | 0.117850 | 0.145131 |
| HSTU | 32-dim / 2 layers, 10 ep (3-seed mean) | 0.927525 | 0.175773 | 0.256291 | 0.117937 | 0.143949 |
| HLLM | 32-dim / 2 layers, trainable semantic init, 10 ep (3-seed mean) | 0.927540 | 0.164073 | 0.242329 | 0.110496 | 0.135710 |
| SASRec | 32-dim / 2 layers, 10 ep (3-seed mean) | 0.924747 | 0.163135 | 0.239680 | 0.110517 | 0.135133 |
| TIGER | Paper T5 (128-dim / 4+4 layers, `init=0.1`), 10 ep (3-seed mean) | — | 0.162141 | 0.236976 | 0.109576 | 0.133655 |

Shared input SHA-256 fingerprints for exact reproduction:
- `ratings.dat`: `506d64ca44484487c11dc2d9a28de5c54948213e6b96285e298afe28d6ea4e0f`
- `interactions.csv`: `ad7ee139ebd04eb795e3f1bbb69e9b4ac3f1ede24ad56eb5b4c62efe2251c550`
- `movie_id_map.json`: `493e7d65bd45f57e69ac34af1b6be4338e8ab4fda8855adcbc7d1b0ebfc1bd7b`
- `item_embeddings.pt`: `0999a2f2690f41685e9f532bfa9e9c6b0eebde75ed18262baf8249979ffee93d`
- `semantic_ids.json`: `5a1a0ba6666d4953283d81b9483e3141c53735ac000883daa2dbe6ffccae1f55`
- `movies.dat`: `0140fc2356357c1a851d0f52e893a1e4d3696df632c4141cea8d5bc3d621f0b9`

## Avazu_x1

All three models use the published Avazu_x1 splits and train for two epochs. Validation click AUC selects the checkpoint. Both metrics use predictions from that checkpoint, evaluated on the CPU across all 8,085,794 test impressions. Higher ROC AUC indicates better ordering of positives relative to negatives. Lower LogLoss indicates better agreement between predicted probabilities and observed labels. [FuxiCTR metric implementation](https://github.com/reczoo/FuxiCTR/blob/main/fuxictr/metrics.py)

| Model | Torch-RecHub AUC ↑ | Torch-RecHub LogLoss ↓ | BARS AUC ↑ | BARS LogLoss ↓ |
| --- | ---: | ---: | ---: | ---: |
| WideDeep | 0.758915 | 0.369409 | 0.7649 | 0.3665 |
| DeepFM | 0.758300 | 0.369325 | 0.7648 | 0.3667 |
| DCN | 0.759873 | 0.369670 | 0.7652 | 0.3665 |

The BARS settings use 10-dimensional embeddings on this split. These runs use 16 dimensions. The project example fits the vocabulary and scaler across all three splits and also casts the first three scaled fields to categorical IDs. Reproducing a published score requires matching the inputs and training settings as well as the metric. [BARS evaluation settings](https://openbenchmark.github.io/BARS/CTR/leaderboard/avazu_x1.html) · [BARS published scores](https://raw.githubusercontent.com/reczoo/RecBench/main/docs/CTR/leaderboard/avazu_x1.csv)

## Criteo

Both models trained for two epochs with seed 2022 on a random 70/10/20 split of impressions. ROC AUC and LogLoss use the same checkpoint evaluated on the CPU across all 9,168,125 test impressions. The scaler and vocabularies are fitted on training rows. DeepFM also maps categories occurring fewer than ten times in training to 0 and shares 26 categorical embeddings between its deep and FM branches.

| Model | AUC ↑ | LogLoss ↓ |
| --- | ---: | ---: |
| WideDeep | 0.790378 | 0.459636 |
| DeepFM | 0.804685 | 0.446696 |

## Census-Income

All models trained for ten epochs on the published splits and were evaluated on 49,881 test records. Validation income AUC selects a single checkpoint for all tasks. The targets are membership in the `50000+` income bracket and never having married. ESMM also predicts whether both conditions hold. The two PLE rows use different numbers of extraction levels.

| Model | Income AUC ↑ | Marital status AUC ↑ | Joint label AUC ↑ |
| --- | ---: | ---: | ---: |
| SharedBottom | 0.951358 | 0.994704 | — |
| ESMM | 0.841657 | 0.991467 | 0.970112 |
| MMOE | 0.951119 | 0.994779 | — |
| PLE (1 level) | 0.948204 | 0.994738 | — |
| PLE (2 levels) | 0.950635 | 0.994746 | — |
| AITM | 0.949838 | 0.994583 | — |

## AliExpress-US

Both models trained for two epochs. About 10% of search IDs from the training file were held out for validation. Validation conversion AUC selects the checkpoint. Both click and conversion AUC cover all 7,460,564 test impressions. The US archive is a public mirror. Two conversion labels differ in the 20 test rows checked against the bundled sample. The table uses the mirror labels. [US dataset mirror](https://drive.google.com/file/d/1oM9IcBYsaI7xJ2i6l-BnjUadU2YKquk0/view)

| Model | Click AUC ↑ | Conversion AUC ↑ |
| --- | ---: | ---: |
| SharedBottom | 0.698530 | 0.795083 |
| AITM | 0.692870 | 0.770054 |

## Data splits

| Dataset | Training examples | Validation examples | Test examples | Training batch size |
| --- | ---: | ---: | ---: | ---: |
| MovieLens-1M | 982,089 | 6,040 | 6,040 | 512 |
| MovieLens-1M (sequence) | 647,619 (6,040 sequences) | 6,040 | 6,040 | 64 / 256 / 128 |
| Avazu_x1 | 28,300,276 | 4,042,897 | 8,085,794 | 8,192 |
| Criteo | 32,088,431 | 4,584,061 | 9,168,125 | 16,384 |
| Census-Income | 199,523 | 49,881 | 49,881 | 1,024 |
| AliExpress-US | 17,937,787 | 1,994,262 | 7,460,564 | 10,240 |

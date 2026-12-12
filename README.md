# MovieLens Recommendation Diversity

![From movie ratings to 200 model-ranked candidates and a reranked top 10.](reports/figures/recommendation-workflow.png)

This package trains DeepFM, DCN-M and DIN on MovieLens 1M and exports 200 candidate films per user. For each model, we compared the original top 10 with the lists produced by reranking those same candidates using maximal marginal relevance (MMR), genre calibration or a determinantal point process (DPP).

## Test results

All three methods increased genre diversity and brought the recommended genre mix closer to users’ rating histories. The table shows **intra-list diversity (ILD@10)**, the mean genre distance between pairs of recommended films. Higher values mean a more varied list. Results cover 955 held-out users, averaged across 24 configurations and three seeds per model.

| Base model | Original | MMR | Genre calibration | DPP |
| --- | ---: | ---: | ---: | ---: |
| DeepFM | 0.630 | 0.726 | 0.642 | 0.698 |
| DCN-M | 0.622 | 0.718 | 0.642 | 0.772 |
| DIN | 0.627 | 0.735 | 0.650 | 0.705 |

![Change in NDCG@10 relative to each model’s original ranking. Only the interval for DIN with DPP lies entirely above zero.](reports/figures/test-accuracy.png)

DPP gave DCN-M the largest diversity gain (+0.150 ILD@10), with a 1.01% decrease in mean NDCG@10. On DIN, DPP increased mean NDCG@10 by 1.05%. [Full test results (CSV)](reports/test_results.csv)

## Project Organization

```text
├── data/raw/ml-1m/    Original ratings, movie and user tables, and usage terms
├── models/            Checkpoints, candidate lists and evaluation metrics
├── notebooks/         Exploratory notebooks
├── reports/           Held-out test results and figures
├── src/
│   ├── config/        Experiment settings and dataset checksums
│   ├── data/          Chronological splits, histories and input features
│   ├── modeling/      Model definitions, training and prediction
│   └── experiments/   Run selection, checkpoints, snapshots and run registry
├── tests/             Pipeline and regression tests
├── pyproject.toml     Package metadata and command-line entry points
└── uv.lock            Pinned dependencies
```

## Getting Started

Run from the project root with uv and Python 3.11. Download MovieLens 1M from GroupLens before running the tests or training. The tests run on CPU. Full training defaults to two CUDA GPUs and 216 runs.

```bash
uv sync --locked
curl -fL https://files.grouplens.org/datasets/movielens/ml-1m.zip -o data/raw/ml-1m.zip
unzip -nq data/raw/ml-1m.zip -d data/raw
uv run pytest -q
uv run recsys-train --models deepfm --configs emb32_mlp128x64_lr1e-03_reg0e+00 --seeds 101 --gpus 0
```

Results are written to `models/training_protocol_v3/`. Use the same selection with `--evaluate-test` to score saved checkpoints. Run `uv run recsys-train --help` for all options.

## License

The project code is licensed under the [MIT License](LICENSE). MovieLens 1M has separate research-use terms. Redistributing the dataset, including in a public GitHub repository, requires permission from GroupLens. [MovieLens usage terms](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt)

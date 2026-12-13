# Machine-Generated Text Detection

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![uv locked](https://img.shields.io/badge/uv-locked-6E56CF?style=flat-square&logo=uv&logoColor=white)
![Ruff 0.17.7](https://img.shields.io/badge/Ruff-0.17.7-316DCA?style=flat-square&logo=ruff&logoColor=white)
![FastAPI 0.168.0](https://img.shields.io/badge/FastAPI-0.168.0-009688?style=flat-square&logo=fastapi&logoColor=white)
![Transformers 5.27.1](https://img.shields.io/badge/Transformers-5.27.1-D99000?style=flat-square&logo=huggingface&logoColor=white)

## Overview

Multilingual binary classification experiments for SemEval 2024 Task 8,
Subtask A. The project compares XLM-RoBERTa, mDeBERTa-v3, and multilingual
MiniLM. A FastAPI service exposes inference from a saved classifier checkpoint.

## Use cases

- **Review queue.** Use the API to prioritize submitted text for manual review.
  Treat the output as a triage signal and keep authorship decisions with a
  reviewer who can consider other evidence.
- **Detector evaluation.** Use the benchmark to see how a score threshold
  behaves across languages, sources, and document lengths before using it
  in a review workflow.

## Quick start

Requires Python 3.12 and uv. Run these commands from the repository root.

```bash
uv sync --locked
uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open the [local API docs](http://127.0.0.1:8000/docs). The health endpoint works
before loading a model. Prediction requires a local checkpoint built with
the repository's `EncoderClassifier` and access to the matching base model
and tokenizer through Hugging Face or its local cache.

The default checkpoint path is
`checkpoints/text-detection/mdeberta_processed_article/best_model.pt`.
Train it as described below or set `CHECKPOINT_PATH` before starting the API.
The API reads the encoder name and token limit from the checkpoint metadata.
See [`models/README.md`](models/README.md) for overrides and the file format.

## Usage

Run these commands in another terminal from the repository root.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/ready
curl -fsS http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  --data-binary @examples/request.json
```

`/ready` returns HTTP 503 when the checkpoint or base model cannot load.
`/predict` returns `label` (`human` or `machine`), `probability_human`, and
`probability_machine` for the input text.

### Docker

The Docker image uses CPU PyTorch. Build it and mount the local checkpoint directory.

```bash
docker build -t text-detection-api .
docker run --rm -p 127.0.0.1:8000:8000 \
  -v "$PWD/checkpoints:/app/checkpoints:ro" \
  text-detection-api
```

Published GitHub releases build the CPU image at
`ghcr.io/simply-mike/machine-generated-text-detection` with the release tag.

## How it works

- [Training](src/training.py) compares base and processed setups. The processed
  setup adds text cleaning, long-text splitting, and label smoothing. The
  transformer encodes tokens, then the [classifier](src/modeling.py) averages
  non-padding token vectors and passes the result through an MLP to produce
  two logits. Fine-tuning proceeds in stages, and the checkpoint is selected
  by F1 on the development split.
- [Serving](src/inference.py) applies shared text cleaning and keeps the first
  configured token window, which is 256 tokens by default. It returns the
  highest-scoring label and the two softmax scores. The API field names say
  `probability_*`, and the values should be interpreted as model scores.
- The [document benchmark](reports/document-benchmark.md) tests what changes
  when the model reads different parts of a document. It includes a character
  TF-IDF and logistic regression baseline and can compare transformer
  truncation with overlapping windows when given a trained checkpoint.

## Reproduce training

Place the SemEval multilingual train and development JSONL files as specified in
[the dataset setup](data/README.md). Train the default mDeBERTa configuration from
the repository root.

```bash
uv run --locked python -m src.training
```

Use `--experiment all` to run all six encoder and preprocessing combinations.
Training writes the selected checkpoint to `checkpoints/text-detection/`,
TensorBoard events to `runs/text-detection/`, and validation metrics to
`outputs/text-detection/metrics.csv`.

On Linux, CUDA training uses the separate locked dependency group.

```bash
uv run --locked --no-group cpu --group cuda python -m src.training --device cuda
```

Inspect training results in the [report notebook](notebooks/text_detection_report.ipynb).

## Results

The historical transformer experiments use 12,000 original training samples
and 3,000 validation samples. Long-text splitting expands the training data to
204,274 fragments. The best run, `mdeberta_processed_article`, achieved
**0.7757 F1** and **0.7627 accuracy** on validation. The original weights for
that run are unavailable. [Full experiment comparison](reports/results.md)

In the separate TF-IDF benchmark, a threshold targeting a 5% false-positive
rate on development data flagged **22.53% of human texts** on the official
test when the model read the first 2,048 characters. It detected **66.08% of
machine texts** at that threshold. The report breaks these rates down by
language, document length, and source. [Held-out benchmark](reports/document-benchmark.md)

## Checks

```bash
uv run --locked ruff check
uv run --locked python -m unittest discover -s tests -v
```

## Project structure

| Path | Purpose |
| --- | --- |
| [`src/training.py`](src/training.py) | Encoder training and dev checkpoint selection |
| [`src/app/`](src/app/) and [`src/`](src/) | FastAPI routes, model, preprocessing, and inference |
| [`data/README.md`](data/README.md) and [`models/README.md`](models/README.md) | Dataset and checkpoint requirements |
| [`examples/request.json`](examples/request.json) | Sample prediction request |
| [`reports/results.md`](reports/results.md) | Validation metrics and experiment comparison |
| [`reports/document-benchmark.md`](reports/document-benchmark.md) | Held-out threshold and document-length experiment |

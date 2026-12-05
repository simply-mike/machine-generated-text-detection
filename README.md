# Machine-Generated Text Detection

## Overview

Multilingual binary classification experiments for SemEval 2024 Task 8,
Subtask A. The project compares XLM-RoBERTa, mDeBERTa-v3, and multilingual
MiniLM. A FastAPI service exposes inference from a saved classifier checkpoint.

## Quick start

Requires Python 3.12. Run these commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open the [local API docs](http://127.0.0.1:8000/docs). The health endpoint works
before loading a model. Prediction requires a local checkpoint built with
the repository's `EncoderClassifier` and access to the matching base model
and tokenizer through Hugging Face or its local cache.

The default checkpoint path is
`checkpoints/task7/article_style/mdeberta_processed_article/best_model.pt`.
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

With the checkpoint under `checkpoints/`, build the image and mount the weights.

```bash
docker build -t text-detection-api .
docker run --rm -p 127.0.0.1:8000:8000 \
  -v "$PWD/checkpoints:/app/checkpoints:ro" \
  text-detection-api
```

## Reproduce training

Place the SemEval multilingual train and development JSONL files as specified in
[`data/README.md`](data/README.md). From the repository root, open the notebook.

```bash
jupyter notebook notebooks/machine_generated_text_detection.ipynb
```

Use the Python kernel from `.venv`. The notebook uses paths relative to the
repository root. If `%pwd` shows the `notebooks/` directory, run `%cd ..`
in a new first cell, then run the notebook in order.

The notebook saves the best checkpoint from each run. To inspect the logs,
run `tensorboard --logdir runs/task7` from the repository root.

## Results

The experiments use 12,000 original training samples and 3,000 validation
samples. Long-text splitting expands the training data to 204,274 fragments.
Each classifier uses mean pooling over non-padding tokens, an MLP head, and
staged fine-tuning. The processed setup adds text cleaning, long-text splitting,
and label smoothing for training.

The best run, `mdeberta_processed_article`, achieved **0.7757 F1** and
**0.7627 accuracy** on validation. The notebook and API share the classifier
and text normalization code. Both validation and serving clean each text and
truncate it to the configured token limit. See the [full experiment comparison](reports/results.md).

## Project structure

| Path | Purpose |
| --- | --- |
| [`notebooks/`](notebooks/) | Training and validation experiments |
| [`app/`](app/) and [`src/`](src/) | FastAPI routes, model, preprocessing, and inference |
| [`data/README.md`](data/README.md) and [`models/README.md`](models/README.md) | Dataset and checkpoint requirements |
| [`examples/request.json`](examples/request.json) | Sample prediction request |
| [`reports/results.md`](reports/results.md) | Validation metrics and experiment comparison |
| [`reports/document-benchmark.md`](reports/document-benchmark.md) | Held-out threshold and document-length experiment |

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

from src.preprocessing import clean_text

DATA = Path("data/semeval")
LEGACY_DATA = Path("SemEval2024-task8/subtaskA/data")
if not DATA.is_dir() and LEGACY_DATA.is_dir():
    DATA = LEGACY_DATA
CHAR_BUDGET = 2048


def load_split(path: Path, limit_per_label: int | None = None, seed: int = 42) -> list[dict]:
    """Read labelled JSONL, optionally sampling each class without loading the full split."""
    rng = random.Random(seed)
    buckets = {0: [], 1: []}
    sizes = Counter()
    with path.open(encoding="utf-8") as file:
        for line_num, line in enumerate(file, start=1):
            example = json.loads(line)
            label = example.get("label")
            if label not in buckets or not isinstance(example.get("text"), str):
                raise ValueError(f"{path}:{line_num} needs text and a binary gold label.")
            sizes[label] += 1
            bucket = buckets[label]
            row = (example["text"], label, example.get("domain") or example.get("source") or "unknown")
            if limit_per_label is None or len(bucket) < limit_per_label:
                bucket.append(row)
            else:
                replacement = rng.randrange(sizes[label])
                if replacement < limit_per_label:
                    bucket[replacement] = row
    if not all(buckets.values()):
        raise ValueError(f"{path} must contain both classes.")
    return [
        {"text": clean_text(text), "label": label, "domain": domain}
        for bucket in buckets.values() for text, label, domain in bucket
    ]


def threshold_for_fpr(labels: np.ndarray, scores: np.ndarray, max_fpr: float) -> float:
    """Select the lowest threshold that meets the dev false-positive budget."""
    human_scores = scores[labels == 0]
    allowed = int(max_fpr * human_scores.size)
    cutoff_index = human_scores.size - allowed - 1
    return float(np.partition(human_scores, cutoff_index)[cutoff_index])


def metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    machine = labels == 1
    predicted = scores > threshold
    tp = int(np.count_nonzero(machine & predicted))
    fp = int(np.count_nonzero(~machine & predicted))
    positives = int(machine.sum())
    negatives = len(labels) - positives
    return {
        "documents": len(labels),
        "human_documents": negatives,
        "machine_documents": positives,
        "accuracy": float((predicted == machine).mean()),
        "machine_f1": 2 * tp / (positives + tp + fp) if positives + tp + fp else 0.0,
        "machine_recall": tp / positives if positives else None,
        "false_positive_rate": fp / negatives if negatives else None,
        "roc_auc": float(roc_auc_score(labels, scores)) if positives and negatives else None,
    }


def evaluate_scores(
    dev: list[dict], test: list[dict], dev_scores: np.ndarray, test_scores: np.ndarray, max_fpr: float
) -> dict:
    dev_labels = np.array([row["label"] for row in dev])
    test_labels = np.array([row["label"] for row in test])
    threshold = threshold_for_fpr(dev_labels, dev_scores, max_fpr)
    domains = np.array([row["domain"] for row in test])
    lengths = np.array([len(row["text"]) for row in test])
    length_groups = {
        "under_512_chars": lengths < 512,
        "512_to_2047_chars": (lengths >= 512) & (lengths < 2048),
        "2048_chars_or_more": lengths >= 2048,
    }
    return {
        "dev_fpr_budget": max_fpr,
        "threshold_selected_on_dev": threshold,
        "dev_at_selected_threshold": metrics(dev_labels, dev_scores, threshold),
        "test_at_selected_threshold": metrics(test_labels, test_scores, threshold),
        "test_at_0_5": metrics(test_labels, test_scores, 0.5),
        "test_by_domain_at_selected_threshold": {
            domain: metrics(test_labels[domains == domain], test_scores[domains == domain], threshold)
            for domain in sorted(set(domains))
        },
        "test_by_length_at_selected_threshold": {
            group: metrics(test_labels[mask], test_scores[mask], threshold)
            for group, mask in length_groups.items() if mask.any()
        },
    }


def text_view(text: str, include_tail: bool) -> str:
    if include_tail and len(text) > CHAR_BUDGET:
        half = CHAR_BUDGET // 2
        return text[:half] + " " + text[-(half - 1):]
    return text[:CHAR_BUDGET]


def baseline_scores(
    train: list[dict], dev: list[dict], test: list[dict], include_tail: bool
) -> tuple[np.ndarray, np.ndarray]:
    pipeline = make_pipeline(
        TfidfVectorizer(
            analyzer="char", ngram_range=(3, 5), min_df=3, max_features=100_000,
            sublinear_tf=True, dtype=np.float32,
        ),
        LogisticRegression(max_iter=500),
    )
    pipeline.fit(
        [text_view(row["text"], include_tail) for row in train],
        [row["label"] for row in train],
    )
    return (
        pipeline.predict_proba([text_view(row["text"], include_tail) for row in dev])[:, 1],
        pipeline.predict_proba([text_view(row["text"], include_tail) for row in test])[:, 1],
    )


def _checkpoint_batch_scores(
    model, texts: list[str], use_windows: bool, batch_size: int
) -> list[float]:
    """Score each cleaned document with one token sequence or pooled overlapping windows."""
    import torch

    if use_windows and not model.tokenizer.is_fast:
        raise ValueError("Sliding-window inference requires a fast tokenizer.")
    token_budget = model.max_length - model.tokenizer.num_special_tokens_to_add(pair=False)
    if token_budget < 1:
        raise ValueError("max_length must leave room for at least one content token.")
    tokens = model.tokenizer(
        texts,
        truncation=True,
        max_length=model.max_length,
        stride=min(64, token_budget // 4) if use_windows else 0,
        return_overflowing_tokens=use_windows,
    )
    owners = tokens.pop("overflow_to_sample_mapping", list(range(len(texts))))
    margins = torch.zeros(len(texts))
    counts = torch.zeros(len(texts))
    with torch.inference_mode():
        for start in range(0, len(owners), batch_size):
            stop = min(start + batch_size, len(owners))
            batch = [
                {name: values[index] for name, values in tokens.items()}
                for index in range(start, stop)
            ]
            padded = model.tokenizer.pad(batch, return_tensors="pt").to(model.device)
            logits = model.model(**padded)
            owners_batch = torch.tensor(owners[start:stop])
            margins.index_add_(0, owners_batch, (logits[:, 1] - logits[:, 0]).float().cpu())
            counts.index_add_(0, owners_batch, torch.ones_like(owners_batch, dtype=torch.float32))
    return torch.sigmoid(margins / counts).tolist()


def checkpoint_scores(model, examples: list[dict], aggregation: str, batch_size: int) -> np.ndarray:
    scores = []
    for start in range(0, len(examples), batch_size):
        batch = [example["text"] for example in examples[start : start + batch_size]]
        scores.extend(_checkpoint_batch_scores(model, batch, aggregation == "mean_logits", batch_size))
    return np.array(scores)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate document-level classifiers on the labelled SemEval multilingual splits.")
    parser.add_argument("--train", type=Path, default=DATA / "subtaskA_train_multilingual.jsonl")
    parser.add_argument("--dev", type=Path, default=DATA / "subtaskA_dev_multilingual.jsonl")
    parser.add_argument("--test", type=Path, default=DATA / "subtaskA_multilingual.jsonl")
    parser.add_argument("--train-per-label", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-dev-fpr", type=float, default=0.05)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model-name")
    parser.add_argument("--device")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--checkpoint-only", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.max_dev_fpr < 1:
        parser.error("--max-dev-fpr must be at least 0 and below 1.")
    if args.train_per_label < 1 or args.batch_size < 1:
        parser.error("Training and batch sizes must be positive.")
    if args.checkpoint_only and args.checkpoint is None:
        parser.error("--checkpoint-only requires --checkpoint.")
    split_paths = [args.dev, args.test] + ([] if args.checkpoint_only else [args.train])
    if len({path.resolve() for path in split_paths}) != len(split_paths):
        parser.error("Train, development and test paths must be different.")
    for path in split_paths:
        if not path.is_file():
            parser.error(f"{path} is missing. See data/README.md for the labelled data.")
    dev = load_split(args.dev)
    test = load_split(args.test)
    results = {}
    summary = {"seed": args.seed, "training_documents": None, "models": results}
    if not args.checkpoint_only:
        train = load_split(args.train, args.train_per_label, args.seed)
        summary["training_documents"] = len(train)
        for variant, include_tail in (("char_tfidf_head", False), ("char_tfidf_head_tail", True)):
            print(f"Fitting and evaluating {variant}", file=sys.stderr, flush=True)
            dev_scores, test_scores = baseline_scores(train, dev, test, include_tail)
            results[variant] = evaluate_scores(dev, test, dev_scores, test_scores, args.max_dev_fpr)
    if args.checkpoint is not None:
        from src.inference import TextDetectionModel

        model = TextDetectionModel(args.model_name, str(args.checkpoint), device=args.device)
        for aggregation in ("truncate", "mean_logits"):
            print(f"Scoring checkpoint with {aggregation}", file=sys.stderr, flush=True)
            dev_scores = checkpoint_scores(model, dev, aggregation, args.batch_size)
            test_scores = checkpoint_scores(model, test, aggregation, args.batch_size)
            results[f"checkpoint_{aggregation}"] = evaluate_scores(
                dev, test, dev_scores, test_scores, args.max_dev_fpr
            )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

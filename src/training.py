import argparse
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm
from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
    set_seed,
)

from src.config import CHECKPOINTS_DIR, DATA, DEFAULT_EXPERIMENT
from src.modeling import LABEL_NAMES, EncoderClassifier
from src.preprocessing import clean_text, split_long_text

ENCODERS = {
    "xlm_roberta": "xlm-roberta-base",
    "mdeberta": "microsoft/mdeberta-v3-base",
    "minilm": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
}
EXPERIMENTS = {
    f"{key}_{recipe}": (encoder, recipe == "processed_article")
    for key, encoder in ENCODERS.items()
    for recipe in ("original_default", "processed_article")
}
PHASES = ("head", "encoder", "encoder", "encoder", "head")


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int
    batch_size: int
    max_length: int
    device: torch.device
    logs: Path
    checkpoints: Path
    dropout: float = 0.2


def load_training_data(path: Path, limit: int, seed: int) -> pd.DataFrame:
    rows = pd.read_json(path, lines=True)
    if limit and limit < len(rows):
        size = limit // 2
        parts = [
            group.sample(min(size, len(group)), random_state=seed)
            for _, group in rows.groupby("label")
        ]
        rows = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=seed)
    if set(rows["label"].unique()) != {0, 1}:
        raise ValueError(f"{path} must have documents from both classes.")
    return rows.reset_index(drop=True)


def make_loader(rows, tokenizer, config: TrainingConfig, *, shuffle: bool) -> DataLoader:
    dataset = []
    for row in rows.itertuples(index=False):
        encoded = tokenizer(row.text, truncation=True, max_length=config.max_length)
        encoded["labels"] = int(row.label)
        dataset.append(encoded)
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        collate_fn=DataCollatorWithPadding(tokenizer, return_tensors="pt"),
    )


def configure_optimizer(model, phase: str, is_mdeberta: bool):
    model.encoder.requires_grad_(False)
    modules = [(model.classifier, 2e-5)]
    if phase == "encoder":
        if is_mdeberta:
            for layer in model.encoder.encoder.layer[-2:]:
                layer.requires_grad_(True)
            modules = [(model.classifier, 5e-6), (model.encoder, 5e-7)]
        else:
            model.encoder.requires_grad_(True)
            modules.append((model.encoder, 1e-5))
    groups = []
    for module, rate in modules:
        decay, no_decay = [], []
        for name, parameter in module.named_parameters():
            if parameter.requires_grad:
                normalized = name.lower().replace("_", "")
                target = no_decay if "bias" in normalized or "layernorm" in normalized else decay
                target.append(parameter)
        for parameters, weight_decay in ((decay, 0.01), (no_decay, 0.0)):
            if parameters:
                groups.append({"params": parameters, "lr": rate, "weight_decay": weight_decay})
    return torch.optim.AdamW(groups)


def run_epoch(
    model, loader, loss_fn, device, optimizer=None, scheduler=None
) -> tuple[float, list[int], list[int]]:
    training = optimizer is not None
    model.train(training)
    losses, labels, predictions = [], [], []
    with torch.set_grad_enabled(training):
        for batch in tqdm(loader, leave=False, disable=not training):
            batch = {key: value.to(device) for key, value in batch.items()}
            targets = batch.pop("labels")
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(**batch)
            loss = loss_fn(logits, targets)
            if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                raise RuntimeError("Training or evaluation produced non-finite logits or loss.")
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
            else:
                labels.extend(targets.cpu().tolist())
                predictions.extend(logits.argmax(dim=1).cpu().tolist())
            losses.append(loss.item())
    return sum(losses) / len(losses), labels, predictions


def save_checkpoint(path: Path, state: dict) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(state, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def train_experiment(
    name, encoder, processed, train_rows, dev_rows, config: TrainingConfig
) -> dict:
    if processed:
        train_rows = train_rows.assign(
            text=train_rows["text"].map(lambda text: split_long_text(clean_text(text)))
        )
        train_rows = train_rows.explode("text", ignore_index=True)
    tokenizer = AutoTokenizer.from_pretrained(encoder)
    train_loader = make_loader(train_rows, tokenizer, config, shuffle=True)
    dev_loader = make_loader(dev_rows, tokenizer, config, shuffle=False)
    model = EncoderClassifier(encoder, dropout=config.dropout).to(config.device)
    train_loss = nn.CrossEntropyLoss(label_smoothing=0.1 if processed else 0.0)
    dev_loss = nn.CrossEntropyLoss()
    phases = [PHASES[min(epoch, len(PHASES) - 1)] for epoch in range(config.epochs)]
    destination = config.checkpoints / name / "best_model.pt"
    destination.parent.mkdir(parents=True, exist_ok=True)
    best = None
    optimizer = scheduler = None
    with SummaryWriter(str(config.logs / name)) as writer:
        for epoch, phase in enumerate(phases):
            if epoch == 0 or phase != phases[epoch - 1]:
                end = next(
                    (i for i in range(epoch + 1, len(phases)) if phases[i] != phase), len(phases)
                )
                steps = len(train_loader) * (end - epoch)
                optimizer = configure_optimizer(model, phase, "mdeberta" in encoder.lower())
                scheduler = get_linear_schedule_with_warmup(
                    optimizer, max(1, int(steps * 0.1)), steps
                )
            loss, _, _ = run_epoch(
                model, train_loader, train_loss, config.device, optimizer, scheduler
            )
            validation_loss, labels, predictions = run_epoch(
                model, dev_loader, dev_loss, config.device
            )
            metrics = {
                "epoch": epoch + 1,
                "eval_accuracy": accuracy_score(labels, predictions),
                "eval_f1": f1_score(labels, predictions, zero_division=0),
                "machine_precision": precision_score(labels, predictions, zero_division=0),
                "machine_recall": recall_score(labels, predictions, zero_division=0),
            }
            writer.add_scalar("loss/train", loss, epoch + 1)
            writer.add_scalar("loss/dev", validation_loss, epoch + 1)
            writer.add_scalar("metrics/f1", metrics["eval_f1"], epoch + 1)
            writer.add_scalar("metrics/accuracy", metrics["eval_accuracy"], epoch + 1)
            print(f"{name} epoch {epoch + 1}: dev F1={metrics['eval_f1']:.4f}", flush=True)
            if best is None or metrics["eval_f1"] > best["eval_f1"]:
                best = metrics
                save_checkpoint(
                    destination,
                    {
                        "state_dict": model.state_dict(),
                        "model_name": encoder,
                        "label_names": LABEL_NAMES,
                        "max_length": config.max_length,
                        "dropout": config.dropout,
                    },
                )
    return {"experiment": name, "model_name": encoder, "train_size": len(train_rows), **best}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train SemEval text classifiers and select checkpoints on dev F1."
    )
    parser.add_argument("--experiment", choices=[*EXPERIMENTS, "all"], default=DEFAULT_EXPERIMENT)
    parser.add_argument("--model-name")
    parser.add_argument("--train", type=Path, default=DATA / "subtaskA_train_multilingual.jsonl")
    parser.add_argument("--dev", type=Path, default=DATA / "subtaskA_dev_multilingual.jsonl")
    parser.add_argument("--train-limit", type=int, default=12000)
    parser.add_argument("--dev-limit", type=int, default=3000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--logs", type=Path, default=Path("runs/text-detection"))
    parser.add_argument("--checkpoints", type=Path, default=CHECKPOINTS_DIR)
    parser.add_argument("--output", type=Path, default=Path("outputs/text-detection/metrics.csv"))
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.max_length) < 1:
        parser.error("Epochs, batch size, and maximum length must be positive.")
    if any(limit < 0 or limit == 1 for limit in (args.train_limit, args.dev_limit)):
        parser.error("Sampling limits must be 0 (full dataset) or at least 2.")
    if args.model_name and args.experiment == "all":
        parser.error("Select one experiment when overriding the encoder.")
    if args.train.resolve() == args.dev.resolve():
        parser.error("Training and development data must be different files.")
    for path in (args.train, args.dev):
        if not path.is_file():
            parser.error(f"{path} is missing. See data/README.md.")
    set_seed(args.seed)
    train_rows = load_training_data(args.train, args.train_limit, args.seed)
    dev_rows = load_training_data(args.dev, args.dev_limit, args.seed)
    dev_rows["text"] = dev_rows["text"].map(clean_text)
    config = TrainingConfig(
        args.epochs,
        args.batch_size,
        args.max_length,
        torch.device(args.device),
        args.logs,
        args.checkpoints,
    )
    names = EXPERIMENTS if args.experiment == "all" else (args.experiment,)
    results = []
    for name in names:
        encoder, processed = EXPERIMENTS[name]
        results.append(
            train_experiment(
                name, args.model_name or encoder, processed, train_rows, dev_rows, config
            )
        )
    table = pd.DataFrame(results).sort_values("eval_f1", ascending=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()

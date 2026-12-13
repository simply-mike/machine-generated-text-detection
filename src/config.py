from pathlib import Path

DATA = Path("data/semeval")
LEGACY_DATA = Path("SemEval2024-task8/subtaskA/data")
if not DATA.is_dir() and LEGACY_DATA.is_dir():
    DATA = LEGACY_DATA

DEFAULT_EXPERIMENT = "mdeberta_processed_article"
CHECKPOINTS_DIR = Path("checkpoints/text-detection")
DEFAULT_CHECKPOINT = CHECKPOINTS_DIR / DEFAULT_EXPERIMENT / "best_model.pt"
LEGACY_CHECKPOINT = Path("checkpoints/task7/article_style") / DEFAULT_EXPERIMENT / "best_model.pt"

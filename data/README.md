# Data

This project expects the SemEval 2024 Task 8 / Subtask A multilingual data in the following layout:

```text
SemEval2024-task8/
└── subtaskA/
    └── data/
        ├── subtaskA_train_multilingual.jsonl
        └── subtaskA_dev_multilingual.jsonl
```

Expected fields:

- `text`
- `label`
- `model`
- `source`
- `id`

Download the files from the [SemEval Task 8 data release](https://github.com/mbzuai-nlp/SemEval2024-task8)
and place them locally using the structure above.

The document benchmark also reads `subtaskA_multilingual.jsonl` from the same
directory. Use the [labelled test file](https://drive.google.com/file/d/1ed-n8CeqlFPk73jFLbn2JX7RAa2CiKpw/view)
from the organizers' gold-label release. Its rows have `text`, `label`, and `id`.
The [dataset mirror](https://huggingface.co/datasets/anyangsong/SemEval2024-Task8-SubtaskA/tree/main/multilingual)
also supplies domain metadata for the test rows. The published benchmark
verified that all 42,378 text-label pairs match the organizers' release.
The CLI uses `domain` or `source` when present.

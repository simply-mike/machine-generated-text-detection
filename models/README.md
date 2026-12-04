# Model files

Fine-tuned model weights are intentionally not stored in this repository.

The current API serves the custom `EncoderClassifier` checkpoint produced by the training notebook. The expected local structure is:

```text
checkpoints/
└── task7/
    └── article_style/
        └── mdeberta_processed_article/
            └── best_model.pt
```

The notebook writes `best_model.pt` during training. The checkpoint contains:

- `state_dict`
- `model_name`
- `label_names`
- `max_length`
- `dropout`

Set `CHECKPOINT_PATH` to load a different checkpoint. For notebook-generated
checkpoints, the service uses the saved encoder, token limit, and dropout.
`MODEL_NAME` can select an encoder for older state-dict-only files and must
match the encoder saved in the checkpoint when present. `MAX_LENGTH` and
`DROPOUT` override the saved values when set.

The defaults for state-dict-only checkpoints are:

```text
MODEL_NAME=microsoft/mdeberta-v3-base
CHECKPOINT_PATH=checkpoints/task7/article_style/mdeberta_processed_article/best_model.pt
MAX_LENGTH=256
DROPOUT=0.2
```

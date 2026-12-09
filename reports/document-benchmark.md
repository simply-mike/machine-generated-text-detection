# Held-out document benchmark

## Protocol

The character TF-IDF and logistic regression baselines train on 12,000 balanced
documents sampled from the SemEval multilingual training split with seed 42.
Both use character 3–5-grams and a 2,048-character budget. One uses the start
of each document. The other shares the budget between the start and end.

The decision threshold is chosen on all 4,000 development documents for a
5% false-positive budget. It is then applied unchanged to 42,378 official
test documents. Test domains come from the dataset mirror. All 42,378
text-label pairs match the organizers' gold file.

## Reproduce

Use the [dataset setup](../data/README.md), then run from the project root.

```bash
uv run --locked python -m src.benchmark
```

The published run used Python 3.12 and scikit-learn 1.10.0.

## Results

| Input | Dev threshold | Dev machine recall at 5% FPR | Test accuracy at 0.5 | Test ROC AUC | Test machine recall at dev threshold | Test FPR at dev threshold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First 2,048 characters | 0.463946 | 4.90% | **72.94%** | 0.7807 | 66.08% | **22.53%** |
| Start and end, same budget | 0.452446 | 5.45% | 72.25% | 0.7810 | **66.72%** | 25.70% |

At the dev-selected operating points, test false positives were more than four
times the dev budget. The tail added 0.63 percentage points of recall on test
and 3.17 points of false positives. Accuracy at a fixed threshold of 0.5 was
higher with the first 2,048 characters.

### By domain and document length

The following rows use the first 2,048 characters and its dev-selected threshold.

| Test group | Documents | Machine recall | False-positive rate |
| --- | ---: | ---: | ---: |
| Arabic | 2,103 | 5.35% | 0.60% |
| German | 6,000 | 0.00% | 0.00% |
| Italian | 6,075 | 0.10% | 0.00% |
| OUTFOX | 28,200 | 97.13% | 34.49% |
| Under 512 characters | 53 | 36.00% | 0.00% |
| 512–2,047 characters | 19,244 | 51.08% | 21.13% |
| 2,048 characters or more | 23,081 | 76.35% | 23.99% |

The aggregate test score mostly reflects OUTFOX, which accounts for about
two-thirds of the test set. At this operating point, the baseline misses
almost all generated German and Italian documents.

## Experimental encoder scoring

With a trained checkpoint, the evaluator compares truncation and overlapping
token windows by averaging logit margins per document.

```bash
uv run --locked python -m src.benchmark --checkpoint-only \
  --checkpoint checkpoints/task7/article_style/mdeberta_processed_article/best_model.pt
```

Both scoring modes were checked with a small local checkpoint. The original
mDeBERTa checkpoint is unavailable, so its published numbers are the
[historical validation results](results.md).

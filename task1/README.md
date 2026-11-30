# Task 1: outcome prediction

Given a system and its conditions, predict the outcome: a class (Task 1.1) or the saturation concentration (Task 1.2). The inputs are the Atlas input blocks before the reduction to the map; labels, sources and publications are never inputs. Run from this folder.

## 1.1 Classification (`classification.py`)

Gradient-boosted trees (XGBoost, fixed settings, not tuned on any evaluation fold) on the protein (ESM-C components, composition, length, charge, aromaticity), the conditions with their state flags, buffer and additives, and the nucleic acid.

```python
from classification import build_features, make_model, group_cv_auroc, condition_ranges, range_holdout_auroc

X = build_features(records, seqs, esmc)                       # seqs, esmc optional
group_cv_auroc(X, y, records["cluster_30"])                   # folds that hold out whole sequence clusters
range_holdout_auroc(X, y, condition_ranges(records)["pH 5.5-7.5"], k=10)   # k=10 few-shot, k=0 zero-shot
```

`python classification.py ../data/protein/records.tsv` runs both evaluations on a table without sequences.

## 1.2 Regression (`regression.py`)

Predicts log<sub>10</sub> C<sub>sat</sub> from the 623 dilute-phase rows of `data/protein_csat`. A cross-attention network lets the protein attend to condition tokens; the same network with all conditions set to zero is the sequence-only model, and a concatenation MLP and deep imbalanced regression (label-distribution smoothing) are the other variants. Total protein concentration is not an input.

```python
from regression import load_records, run, metrics

R = load_records("../data/protein_csat/records.tsv")
oof = run(R, (emb, comp), scheme="variant", model="attn")     # "random" or "variant" folds; model "attn" or "mlp"
metrics(R, oof, by="uniprot")                                 # RMSE and within-scan Spearman rho
```

`emb` and `comp` are, per record, the ESM-C embedding and the composition of its sequence (the tables hold no sequences).

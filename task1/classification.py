"""Task 1.1 reference implementation: condition-aware phase-outcome classification (manuscript Methods, "Task 1.1").

A record becomes the vector v of the Atlas input blocks before reduction to the map: protein (ESM-C embedding -> 32 principal
components, amino-acid composition, length, net charge per residue, aromatic fraction, construct flags), conditions with state
indicators (observed / missing / absent / room temperature), buffer and additive families, and RNA/DNA length, concentration and
composition. Labels, sources and publications are not inputs. P(y=1 | x, c) = sigmoid(sum_m f_m(v)) is a fixed-setting XGBoost.
Input:  a records table (data/<system>/records.tsv, public columns), optional {record_id or uniprot: sequence}, optional ESM-C matrix.
Output: a feature table, and AUROC under cluster-grouped folds and under condition-range hold-out (few-shot / zero-shot).
Not included: the 112 predefined splits, the RNAPSEC / Droppler / LLPSense comparisons and their protocols, tuning, ensembles, plots.
Median imputation, dropping constant columns and PCA use no labels but are fitted on the table given, as in the experiments.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

AA = "ACDEFGHIKLMNPQRSTVWY"
LOG1P_COLS = ["MgCl2_mM", "NaCl_mM", "KCl_mM", "ionic_strength_mM", "PEG1k", "PEG6k", "PEG20k", "Ficoll", "Dex40", "Dex70", "Glycerol"]
NA_NUM = ["na_len_log10", "na_conc_log10", "na_to_protein_ratio_log10", "na_charge_ratio_log10", "na_gc", "na_purine", "na_maxrun",
          "na_g4", "na_mfe_per_nt", "na_paired_frac", "na_homopolymer", "na_has_sequence"]


def _col(rec, name):
    """Numeric column as a float array; NaN if the column is absent."""
    return pd.to_numeric(rec[name], errors="coerce").to_numpy(float) if name in rec else np.full(len(rec), np.nan)


def _per_record(obj, rec):
    """Align {record_id or uniprot: value} (record_id wins) or a row-aligned array with the records."""
    if obj is None:
        return [None] * len(rec)
    if isinstance(obj, dict):
        return [obj.get(r, obj.get(u)) for r, u in zip(rec["record_id"], rec["uniprot"])]
    return list(obj)


def build_features(records, seqs=None, esmc=None, n_pc=32):
    """Atlas input blocks as a DataFrame (P_ protein, C_ condition, B_ buffer/additive, N_ nucleic acid), aligned with `records`.

    seqs: {record_id or uniprot: sequence}; without it the composition, charge and aromaticity columns are empty and dropped.
    esmc: {record_id or uniprot: mean-pooled ESM-C vector} or an (n_records, d) array; without it the embedding block is omitted.
    """
    rec, n, F = records.reset_index(drop=True), len(records), {}
    # P: protein
    F["P_len_log10"] = np.log10(np.maximum(_col(rec, "seq_len"), 1))
    for c in ("mutation", "fusion", "cleaved", "ptm"):
        F[f"P_{c}"] = _col(rec, c)
    comp = np.full((n, len(AA) + 2), np.nan)
    for i, s in enumerate(_per_record(seqs, rec)):
        if isinstance(s, str) and s:
            s = s.upper()
            comp[i, :20] = [s.count(a) / len(s) for a in AA]
            comp[i, 20] = (s.count("K") + s.count("R") - s.count("D") - s.count("E")) / len(s)   # net charge per residue
            comp[i, 21] = sum(s.count(a) for a in "FWY") / len(s)                                 # aromatic fraction
    for j, name in enumerate([f"aa_{a}" for a in AA] + ["ncpr", "arom"]):
        F[f"P_{name}"] = comp[:, j]
    if esmc is not None:
        E = [None if v is None else np.asarray(v, float) for v in _per_record(esmc, rec)]
        d = next(len(v) for v in E if v is not None)
        E = np.array([np.full(d, np.nan) if v is None else v for v in E])
        ok = np.isfinite(E).all(1)
        U = np.unique(E[ok], axis=0)                                  # one row per distinct embedding, no labels
        pcs = PCA(min(n_pc, *U.shape), random_state=0).fit(U).transform(np.nan_to_num(E))
        pcs[~ok] = np.nan
        for i in range(pcs.shape[1]):
            F[f"P_esmc_pc{i}"] = pcs[:, i]
    # C: conditions and their states
    for c in ("log10_protein_conc_uM", "pH", "temp_C"):
        F[f"C_{c}"] = _col(rec, c)
    for c in LOG1P_COLS:
        F[f"C_log1p_{c}"] = np.log10(1 + np.maximum(_col(rec, c), 0))
    for c in [c for c in rec.columns if c.startswith("st_")]:      # obs is the reference level
        v, blk = rec[c].astype(str).to_numpy(), ("B" if c in ("st_buffer", "st_additive") else "C")
        for lab in ("miss", "zero", "rt", "other", "none"):
            if (v == lab).any():
                F[f"{blk}_{c}_{lab}"] = (v == lab).astype(float)
    # B: buffer and additive families
    for c in [c for c in rec.columns if c.startswith(("buf_", "add_"))]:
        F[f"B_{c}"] = _col(rec, c)
    # N: nucleic acid (constant, then dropped, for protein-only tables)
    cls = rec["na_class"].astype(str).to_numpy() if "na_class" in rec else np.full(n, "none")
    F["N_class_RNA"], F["N_class_DNA"] = (cls == "RNA").astype(float), (cls == "DNA").astype(float)
    for c in NA_NUM + [c for c in rec.columns if c.startswith("na_name_")]:
        F[f"N_{c}"] = _col(rec, c)
    X = pd.DataFrame(F, index=records.index)
    X = X.fillna(X.median()).fillna(0.0)                          # table median; the state columns carry the missingness
    return X.loc[:, X.std() > 1e-9]


def make_model(n_jobs=None):
    """Fixed-setting XGBoost, the same for every split and data set: logistic loss, 300 trees of depth 6, learning rate 0.05,
    row and column subsampling 0.8, L2 leaf-weight penalty 1 (leaf-count penalty gamma left at 0). No early stopping, no tuning."""
    return XGBClassifier(objective="binary:logistic", n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, min_child_weight=1.0, reg_lambda=1.0, tree_method="hist",
                         n_jobs=n_jobs, random_state=0, verbosity=0)


def _auroc(X, y, tr, te, n_jobs=None):
    return float(roc_auc_score(y[te], make_model(n_jobs).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]))


def group_cv_auroc(X, y, groups, n_splits=5, seed=0, n_jobs=None):
    """AUROC under folds that keep whole groups (e.g. `cluster_30`) out of training. Returns (mean over folds, per-fold list).
    Records with an empty group form their own groups."""
    X, y = np.asarray(X, float), np.asarray(y, int)
    g = pd.Series(groups).reset_index(drop=True)
    g = g.where(g.notna(), pd.Series([f"_single{i}" for i in range(len(g))])).astype(str).to_numpy()
    aucs = [_auroc(X, y, tr, te, n_jobs) for tr, te in StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(X, y, g)
            if len(set(y[te])) == 2]
    return float(np.mean(aucs)), aucs


def condition_ranges(records):
    """Condition ranges used for hold-out: temperature (<20, 20-30, 30-40, >=40 C), pH (<5.5, 5.5-7.5, >=7.5), protein-concentration
    quintiles. Returns {name: boolean mask}; records with a missing value fall in no range."""
    T, pH, conc = (pd.to_numeric(records[c], errors="coerce") for c in ("temp_C", "pH", "log10_protein_conc_uM"))
    q = pd.qcut(conc, 5, labels=False, duplicates="drop")
    R = {f"temp_C {a}-{b}": (T >= a) & (T < b) for a, b in [(-np.inf, 20), (20, 30), (30, 40), (40, np.inf)]}
    R.update({f"pH {a}-{b}": (pH >= a) & (pH < b) for a, b in [(-np.inf, 5.5), (5.5, 7.5), (7.5, np.inf)]})
    R.update({f"conc quintile {k + 1}": q == k for k in range(5)})
    return {k: np.asarray(v, bool) for k, v in R.items()}


def range_holdout_auroc(X, y, in_range, k=0, seed=0, n_jobs=None):
    """Hold out a condition range. Training: all records outside `in_range` plus k random records from inside it (k=10 few-shot,
    k=0 zero-shot); test: the other records of the range. Returns the AUROC, or None if the test has <20 records or one class."""
    X, y, m = np.asarray(X, float), np.asarray(y, int), np.asarray(in_range, bool)
    inside = np.random.RandomState(seed).permutation(np.flatnonzero(m))
    tr, te = np.concatenate([np.flatnonzero(~m), inside[:k]]), inside[k:]
    if len(te) < 20 or len(set(y[te])) < 2 or len(set(y[tr])) < 2:
        return None
    return _auroc(X, y, tr, te, n_jobs)


if __name__ == "__main__":      # python classification.py ../data/protein/records.tsv  (no sequences: protein block = length and flags)
    rec = pd.read_csv(sys.argv[1], sep="\t", low_memory=False)
    rec = rec[rec["label"].notna()].reset_index(drop=True)
    X, y = build_features(rec), rec["label"].astype(int)
    print(f"{len(rec)} records, {X.shape[1]} features")
    print("cluster_30 folds, AUROC %.3f" % group_cv_auroc(X, y, rec["cluster_30"])[0])
    for name, m in condition_ranges(rec).items():
        for k in (0, 10):
            a = range_holdout_auroc(X, y, m, k)
            print(f"{name:20s} {'few' if k else 'zero'}-shot  " + ("skipped" if a is None else f"AUROC {a:.3f}"))

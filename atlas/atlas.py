"""OpenPhase Atlas: a map of phase-separation experiments.

A record is one experiment: a protein (P), an optional nucleic acid (N), the conditions (C) and the buffer and
additives (B). Records are compared by a weighted block distance and embedded in two dimensions:

    d(r, s) = 0.40 d_P + 0.15 d_N + 0.35 d_C + 0.10 d_B,        every block in [0, 1].

A scalar dimension contributes min(1, |v_r - v_s| / W) when both records report it, 0.5 when only one does and 0
when neither does, so a value that is not reported is a state of the record and is never imputed. Labels, readouts,
sources and papers are not inputs; they only annotate the map.

Input   records in the format of data/<system>/records.tsv (see data/README.md), plus ESM-C embeddings `esmc`
        (n_sequences x d) of the construct sequences and `seq_row`, the row of `esmc` for each record (-1: no
        sequence). The tables do not redistribute sequence text, so the embeddings come from the user.
Output  distance matrix D (n x n, float32), 2-D coordinates (t-SNE initialised from UMAP), neighbour statistics.
Memory  D is n x n: about 0.5 GB for the 11,439 records of the Atlas. Run it on a compute node, not a laptop.

    python atlas/atlas.py --esmc esmc.npy --seq-row seq_row.npy --out atlas_coords.tsv      (from the repository root)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

W_BLOCK = dict(P=0.40, N=0.15, C=0.35, B=0.10)   # default block weights, not tuned
LAM = 0.5                                        # distance when exactly one record reports a dimension
TEMP_PEN = 0.2                                   # measured temperature vs "room temperature only"
SALT = ["MgCl2", "NaCl", "KCl"]
CROWD = ["PEG1k", "PEG6k", "PEG20k", "Ficoll", "Dex40", "Dex70", "Glycerol"]
NA_NAMES = ["polyU", "polyA", "polyC", "polyG", "tRNA", "rRNA", "total_RNA", "mRNA", "G4", "ssDNA", "dsDNA",
            "plasmid_or_long_DNA", "methylated"]
BUF = ["Tris", "HEPES", "phosphate", "goodsMES", "citrate", "acetate", "imidazole", "other"]
ADD = ["reducing", "chelator", "glycerol", "nucleotide", "denaturant", "hexanediol", "detergent", "protein",
       "polyanion", "metal", "dye_probe", "other"]


# ---------------------------------------------------------------- inputs of the blocks
def _scale(x, mode, ok=None):
    """Divide by a robust scale: 'range' = 5th-95th percentile of the observed values, 'pos' = log10(1 + x) and the
    95th percentile of its non-zero values. NaN stays NaN."""
    x = np.asarray(x, float)
    if mode == "pos":
        x = np.log10(1.0 + np.clip(x, 0, None))
        nz = x[~np.isnan(x) & (x > 0)]
        s = np.quantile(nz, 0.95) if len(nz) else 1.0
    else:
        v = x if ok is None else np.where(ok, x, np.nan)
        v = v[~np.isnan(v)]
        s = np.quantile(v, 0.95) - np.quantile(v, 0.05) if len(v) else 1.0
    return x / (s if s > 1e-9 else 1.0)


def _standardise(M, rng, n_pairs=20000):
    """z-score the complete rows, then scale so that the 95th percentile of random pair distances is 1."""
    ok = ~np.isnan(M).any(1)
    if ok.sum() <= 10:
        return np.full_like(M, np.nan)
    Z = (M - M[ok].mean(0)) / (M[ok].std(0) + 1e-6)
    idx = np.where(ok)[0]
    a, b = rng.choice(idx, n_pairs), rng.choice(idx, n_pairs)
    Z = Z / max(np.quantile(np.linalg.norm(Z[a] - Z[b], axis=1), 0.95), 1e-6)
    Z[~ok] = np.nan
    return Z.astype(np.float32)


def build_blocks(df, esmc, seq_row):
    """Numeric inputs of the four blocks from a records table (public column names)."""
    from sklearn.decomposition import PCA
    num = lambda c: pd.to_numeric(df[c], errors="coerce").to_numpy(float)
    st = lambda c: df[c].astype(str).to_numpy()
    rng = np.random.default_rng(0)
    b = {}
    # P: ESM-C mean embedding -> z-score -> PCA 64 -> unit vectors (cosine distance)
    E = np.asarray(esmc, np.float32)
    Z = PCA(min(64, len(E) - 1), random_state=0).fit_transform((E - E.mean(0)) / (E.std(0) + 1e-6))
    Z = Z - Z.mean(0)
    b["Zn"], b["row"] = (Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)).astype(np.float32), np.asarray(seq_row, int)
    # C: protein concentration, pH, temperature (value + state), salts and crowders (each a summed group)
    b["conc"] = _scale(num("log10_protein_conc_uM"), "range", st("st_protein_conc") == "obs")
    b["pH"] = _scale(num("pH"), "range", st("st_pH") == "obs")
    b["temp"] = _scale(num("temp_C"), "range", st("st_temp") == "obs")
    b["temp_state"] = np.where(st("st_temp") == "rt", 1, np.where(st("st_temp") == "miss", 2, 0))
    for name, keys in (("salt", SALT), ("crowd", CROWD)):
        b[name] = [np.where(st(f"st_{k}") == "miss", np.nan,
                            _scale(np.where(st(f"st_{k}") == "miss", np.nan, num(k + "_mM" if k in SALT else k)), "pos"))
                   for k in keys]
    # N: class, name flags, length, concentration, ratio, sequence and fold features
    cls = st("na_class")
    pres = cls != "none"
    b["na_cls"] = np.where(cls == "RNA", 1, np.where(cls == "DNA", 2, 0))
    for k, col in (("na_len", "na_len_log10"), ("na_conc", "na_conc_log10"), ("na_ratio", "na_to_protein_ratio_log10")):
        b[k] = _scale(np.where(pres, num(col), np.nan), "range")
    flags = np.stack([np.nan_to_num(num(f"na_name_{k}")) for k in NA_NAMES], 1)
    b["na_flags"] = np.where(pres[:, None], flags, 0.0).astype(np.float32)
    seqf = np.stack([num("na_gc"), num("na_purine"), np.log10(np.clip(num("na_maxrun"), 1, None)), num("na_g4")], 1)
    fold = np.stack([num("na_mfe_per_nt"), num("na_paired_frac")], 1)
    b["na_seq"], b["na_fold"] = (_standardise(np.where(pres[:, None], M, np.nan), rng) for M in (seqf, fold))
    # B: buffer families and additive classes (multi-hot) with their observed flags
    bm = np.stack([np.nan_to_num(num(f"buf_{k}")) for k in BUF], 1).astype(np.float32)
    bm[st("st_buffer") == "other", BUF.index("other")] = 1.0
    b["buf"], b["buf_obs"] = bm, st("st_buffer") != "miss"
    b["add"], b["add_obs"] = np.stack([np.nan_to_num(num(f"add_{k}")) for k in ADD], 1).astype(np.float32), st("st_additive") != "miss"
    return b


# ---------------------------------------------------------------- block distances (rows i against all records)
def _dim(a, rows):
    """Scalar dimension, NaN = not reported: |dv| if both report it, LAM if one does, 0 if neither does."""
    r, o_r, o_a = a[rows, None], ~np.isnan(a[rows, None]), ~np.isnan(a)[None, :]
    d = np.minimum(np.abs(r - a[None, :]), 1.0)
    return np.where(o_r & o_a, d, np.where(o_r ^ o_a, LAM, 0.0)).astype(np.float32)


def _jaccard(A, rows):
    a = A[rows]
    inter = a @ A.T
    union = a.sum(1)[:, None] + A.sum(1)[None, :] - inter
    return np.where(union > 0, 1.0 - inter / np.maximum(union, 1e-9), 0.0).astype(np.float32)


def _set_dim(A, obs, rows):
    """Set-valued dimension (buffer, additives): Jaccard if both are reported, LAM if one is, 0 if neither is."""
    j, o_r, o_a = _jaccard(A, rows), obs[rows, None], obs[None, :]
    return np.where(o_r & o_a, j, np.where(o_r ^ o_a, LAM, 0.0)).astype(np.float32)


def d_protein(b, rows, tau):
    ra, rb = b["row"][rows], b["row"]
    has_r, has_a = (ra >= 0)[:, None], (rb >= 0)[None, :]
    cos = 1.0 - b["Zn"][np.maximum(ra, 0)] @ b["Zn"][np.maximum(rb, 0)].T
    d = np.minimum(np.where(ra[:, None] == rb[None, :], 0.0, np.clip(cos, 0, None)) / tau, 1.0)
    return np.where(has_r & has_a, d, np.where(has_r ^ has_a, LAM, 0.0)).astype(np.float32)


def d_conditions(b, rows):
    t = b["temp"]
    both = ~np.isnan(t[rows, None]) & ~np.isnan(t)[None, :]
    pen = TEMP_PEN * (both & (b["temp_state"][rows, None] != b["temp_state"][None, :]))
    dims = [_dim(b["conc"], rows), _dim(b["pH"], rows), np.minimum(_dim(t, rows) + pen, 1.0),
            np.minimum(sum(_dim(a, rows) for a in b["salt"]), 1.0),
            np.minimum(sum(_dim(a, rows) for a in b["crowd"]), 1.0)]
    return (sum(dims) / len(dims)).astype(np.float32)


def d_nucleic(b, rows):
    c, a = b["na_cls"][rows, None], b["na_cls"][None, :]
    both, one = (c > 0) & (a > 0), (c > 0) ^ (a > 0)
    dims = [(c != a).astype(np.float32), _jaccard(b["na_flags"], rows)]
    dims += [_dim(b[k], rows) for k in ("na_len", "na_conc", "na_ratio")]
    for k in ("na_seq", "na_fold"):
        Z = b[k]
        ok = ~np.isnan(Z[:, 0])
        zz = np.nan_to_num(Z)
        d2 = (zz[rows] ** 2).sum(1)[:, None] + (zz ** 2).sum(1)[None, :] - 2.0 * zz[rows] @ zz.T
        d = np.minimum(np.sqrt(np.clip(d2, 0, None)), 1.0)
        dims.append(np.where(ok[rows, None] & ok[None, :], d, np.where(ok[rows, None] ^ ok[None, :], LAM, 0.0)))
    # no nucleic acid in either record: 0; in exactly one: 1; in both: mean of the dimensions
    return np.where(both, sum(dims) / len(dims), np.where(one, 1.0, 0.0)).astype(np.float32)


def d_buffer(b, rows):
    return (_set_dim(b["buf"], b["buf_obs"], rows) + _set_dim(b["add"], b["add_obs"], rows)) / 2


def calibrate_protein(b, n_pairs=1_000_000, seed=0):
    """tau_P: 95th percentile of the cosine distance over random pairs of records that have a sequence."""
    rng = np.random.default_rng(seed)
    ok = np.where(b["row"] >= 0)[0]
    s = []
    for _ in range(n_pairs // 100_000):
        ia, ib = b["row"][rng.choice(ok, 100_000)], b["row"][rng.choice(ok, 100_000)]
        s.append(np.where(ia == ib, 0.0, 1.0 - (b["Zn"][ia] * b["Zn"][ib]).sum(1)))
    return max(float(np.quantile(np.clip(np.concatenate(s), 0, None), 0.95)), 1e-6)


def distance_matrix(df, esmc, seq_row, weights=W_BLOCK, chunk=1024):
    """Block distance between all records (Eq. 1 of the manuscript). Weights of 0 drop a block, e.g. P=0 gives the
    condition view of the Atlas."""
    b = build_blocks(df, esmc, seq_row)
    tau, n, w = calibrate_protein(b), len(df), weights
    D = np.empty((n, n), np.float32)
    for i0 in range(0, n, chunk):
        rows = slice(i0, min(n, i0 + chunk))
        D[rows] = (w["P"] * d_protein(b, rows, tau) + w["N"] * d_nucleic(b, rows)
                   + w["C"] * d_conditions(b, rows) + w["B"] * d_buffer(b, rows)) / sum(w.values())
    np.fill_diagonal(D, 0.0)
    return D


def embed(D, perplexity=30, n_neighbors=30, seed=0):
    """t-SNE of the distance matrix, initialised from UMAP on the same distances."""
    import umap
    from sklearn.manifold import TSNE
    U = umap.UMAP(n_neighbors=n_neighbors, min_dist=0.3, metric="precomputed", random_state=seed).fit_transform(D)
    init = (U / U[:, 0].std() * 1e-4).astype(np.float32)
    return TSNE(2, metric="precomputed", init=init, perplexity=perplexity, learning_rate="auto",
                random_state=seed, n_jobs=-1).fit_transform(D)


# ---------------------------------------------------------------- neighbour statistics
def knn(D, k=15, exclude=(), candidates=None, chunk=1024):
    """The k nearest records of each record (self excluded). `exclude`: group arrays (paper, protein, ...);
    records sharing a group with the query are skipped. `candidates`: boolean mask of records that may be neighbours."""
    n = len(D)
    idx = np.full((n, k), -1, np.int32)
    for i0 in range(0, n, chunk):
        i1 = min(n, i0 + chunk)
        blk = D[i0:i1].copy()
        blk[np.arange(i1 - i0), np.arange(i0, i1)] = np.inf
        for g in exclude:
            blk[g[i0:i1, None] == g[None, :]] = np.inf
        if candidates is not None:
            blk[:, ~candidates] = np.inf
        part = np.argpartition(blk, k - 1, axis=1)[:, :k]
        pd_ = np.take_along_axis(blk, part, 1)
        o = np.argsort(pd_, axis=1)
        part, pd_ = np.take_along_axis(part, o, 1), np.take_along_axis(pd_, o, 1)
        idx[i0:i1] = np.where(np.isfinite(pd_), part, -1)
    return idx


def agreement(idx, labels):
    """Neighbour agreement pi_a: mean share of the neighbours with the record's own annotation, and its chance
    level, the sum of squared annotation frequencies. Records without an annotation (NaN) are skipped."""
    code = pd.factorize(pd.Series(labels))[0]
    ok = code >= 0
    nb = np.where(idx >= 0, code[np.clip(idx, 0, None)], -2)
    valid = nb >= 0
    pi = np.where(ok & (valid.sum(1) > 0), ((nb == code[:, None]) & valid).sum(1) / np.maximum(valid.sum(1), 1), np.nan)
    return float(np.nanmean(pi[ok])), float(((np.bincount(code[ok]) / ok.sum()) ** 2).sum())


def label_sharing_auroc(idx, y):
    """AUROC of the mean label of the labelled neighbours as a score for the record's own binary label."""
    from sklearn.metrics import roc_auc_score
    s = np.nanmean(np.where(idx >= 0, y[np.clip(idx, 0, None)], np.nan), axis=1)
    ok = ~np.isnan(y) & ~np.isnan(s)
    return float(roc_auc_score(y[ok], s[ok]))


# ---------------------------------------------------------------- command line
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build the OpenPhase Atlas from the records of data/.")
    ap.add_argument("--esmc", required=True, help=".npy, ESM-C embeddings of the construct sequences (n_seq x d)")
    ap.add_argument("--seq-row", required=True, help=".npy, row of --esmc for each record, in the order of load_atlas()")
    ap.add_argument("--out", default="atlas_coords.tsv")
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # repository root
    from openphase_systems import load_all
    records = pd.concat(load_all().values(), ignore_index=True)       # the 11,439 records of the four systems
    D = distance_matrix(records, np.load(a.esmc), np.load(a.seq_row))
    xy = embed(D)
    pd.DataFrame({"record_id": records["record_id"], "x": xy[:, 0], "y": xy[:, 1]}).to_csv(a.out, sep="\t", index=False)
    print(f"{len(records)} records -> {a.out}")

"""Task 1.2 reference implementation: condition-aware regression of the saturation concentration y = log10 C_sat (uM).

Implements the Task 1.2 Methods: cross-attention regressor f(x, c) = h([Attn(x, c); mean(c)]) in which the protein
vector queries the condition tokens, the same network with all conditions zeroed (sequence only), a concatenation MLP,
LDS sample weights for DIR, two five-fold schemes (random records; A1-LCD variants held out), and RMSE / median
within-scan Spearman rho on out-of-fold predictions averaged over seeds.
Input: data/protein_csat/records.tsv (load_records) and, per record, an ESM-C embedding and composition features given
by the caller; output: out-of-fold predictions and metrics. Not included: figures, per-system tables (experiment
scripts), FDS of DIR, and the computation of embeddings (the public table has no sequences).
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold, KFold

KEEP = ["dilute", "csat_boundary", "dilute_linescan"]             # dilute-phase readouts
TARGET = "log10_value_uM"
# Condition tokens: value + "reported" flag per column (missing = 0, flag 0); additive: concentration, 0 = absent, no flags.
# Columns that are absent or constant in the table are dropped. Total protein concentration is not an input (on
# boundary scans it is the readout). hexanediol_pct, CsCl_M and LiCl_M are not in the public table: add them to use them.
GROUPS = {"thermo": ["temp_C", "pH"], "salt": ["NaCl_mM", "KCl_mM"], "crowd": ["PEG1k", "PEG6k", "PEG20k"],
          "additive": ["add_hexanediol", "hexanediol_pct", "CsCl_M", "LiCl_M"]}
SCAN = ["seq_id", "readout_class", "scan_axis"]                   # a scan: one sequence, readout and scanned condition
AA = "ACDEFGHIKLMNPQRSTVWY"


def load_records(path):
    """Read records.tsv; keep dilute-phase rows with a sequence and a value (623 rows); add `seq_id` (one per sequence)."""
    R = pd.read_csv(path, sep="\t", low_memory=False)
    R = R[R.readout_class.isin(KEEP) & R.uniprot.notna() & R[TARGET].notna()].reset_index(drop=True)
    R["seq_id"] = R.uniprot + "|" + R.protein_name.str.replace(r"^(A1-LCD variant|LCD)\s+", "", regex=True)
    return R


def composition(seq):
    """20 amino-acid fractions + log10 length of one sequence (a row of `comp`)."""
    return np.array([seq.count(a) / len(seq) for a in AA] + [np.log10(len(seq))])


def protein_features(emb, comp, tr, n_pca=16):
    """Protein vector x: ESM-C PCA (fit on the training sequences) + composition, standardised on the training fold."""
    u = np.unique(emb[tr], axis=0)
    X = np.hstack([PCA(min(n_pca, len(u) - 1), random_state=0).fit(u).transform(emb), comp])
    m, s = X[tr].mean(0), X[tr].std(0)
    s[s == 0] = 1
    return ((X - m) / s).astype(np.float32)


def condition_tokens(R, tr, seq_only=False, groups=GROUPS):
    """One (N, d_k) array per condition group, standardised on the training fold; all zeros if seq_only."""
    out = []
    for name, cols in groups.items():
        cols = [c for c in cols if c in R and R[c].nunique(dropna=False) > 1]
        if not cols:
            continue
        C, T = R[cols].to_numpy(float), R[cols].iloc[tr]
        mu, sd = T.mean().fillna(0).to_numpy(), T.std(ddof=0).fillna(0).to_numpy()
        sd = np.where(sd > 0, sd, 1.0)
        obs = ~np.isnan(C)
        Z = np.where(obs, (C - mu) / sd, 0.0)
        G = Z if name == "additive" else np.hstack([Z, obs])
        out.append(np.zeros_like(G, np.float32) if seq_only else G.astype(np.float32))
    return out


class CrossAttnRegressor(nn.Module):
    """f(x, c) = h([Attn(x, c); mean(c)]): query W_Q x, keys/values from the K condition tokens c_k."""

    def __init__(self, d_x, group_dims, E=32, heads=4, drop=0.1):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_x, E), nn.LayerNorm(E), nn.ReLU(), nn.Dropout(drop))
        self.tok = nn.ModuleList(nn.Sequential(nn.Linear(d, E), nn.ReLU(), nn.Dropout(drop), nn.Linear(E, E))
                                 for d in group_dims)
        self.kind = nn.Parameter(torch.randn(len(group_dims), E) * 0.02)        # token-type embedding
        self.attn = nn.MultiheadAttention(E, heads, dropout=drop, batch_first=True)
        self.norm = nn.LayerNorm(E)
        self.h = nn.Sequential(nn.Linear(2 * E, E), nn.LayerNorm(E), nn.ReLU(), nn.Dropout(drop),
                               nn.Linear(E, E // 2), nn.ReLU(), nn.Dropout(drop), nn.Linear(E // 2, 1))

    def forward(self, x, groups):
        q = self.enc(x).unsqueeze(1)                                            # (B, 1, E)
        c = torch.stack([f(g) for f, g in zip(self.tok, groups)], 1) + self.kind  # (B, K, E)
        a, _ = self.attn(q, c, c)                                               # sum_k alpha_k W_V c_k
        return self.h(torch.cat([self.norm(a + q).squeeze(1), c.mean(1)], -1)).squeeze(-1)


class MLPRegressor(nn.Module):
    """Baseline on the concatenated inputs [x; c]; same interface as CrossAttnRegressor."""

    def __init__(self, d_x, group_dims, H=128, drop=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_x + sum(group_dims), H), nn.SiLU(), nn.Dropout(drop),
                                 nn.Linear(H, H), nn.SiLU(), nn.Dropout(drop), nn.Linear(H, 1))

    def forward(self, x, groups):
        return self.net(torch.cat([x, *groups], -1)).squeeze(-1)


MODELS = {"attn": CrossAttnRegressor, "mlp": MLPRegressor}


def lds_weights(y, bin_width=0.25):
    """DIR label-distribution smoothing: weight ~ 1 / (Gaussian-smoothed sqrt of the label-bin count), mean 1."""
    b = np.floor((y - y.min()) / bin_width).astype(int)
    k = np.exp(-0.5 * (np.arange(-2, 3) / 2.0) ** 2)                            # 5-tap Gaussian, sigma 2
    w = 1.0 / np.maximum(np.convolve(np.sqrt(np.bincount(b).astype(float)), k, mode="same")[b], 1e-6)
    return (w / w.mean()).astype(np.float32)


def fit_predict(model, Xtr, Gtr, ytr, Xte, Gte, seed, use_dir=False, epochs=300):
    """MSE on the standardised label (AdamW, batch 64), optionally LDS-weighted; returns test predictions."""
    torch.manual_seed(seed)
    net = MODELS[model](Xtr.shape[1], [g.shape[1] for g in Gtr])
    mu, sd = ytr.mean(), ytr.std()
    t = lambda a: torch.as_tensor(np.asarray(a, np.float32))
    X, G, Y = t(Xtr), [t(g) for g in Gtr], t((ytr - mu) / sd)
    W = t(lds_weights(ytr) if use_dir else np.ones(len(ytr)))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    for _ in range(epochs):
        net.train()
        for i in torch.randperm(len(X)).split(64):
            loss = (W[i] * (net(X[i], [g[i] for g in G]) - Y[i]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        return net(t(Xte), [t(g) for g in Gte]).numpy() * sd + mu


def make_folds(records, scheme="random", n_splits=5, variant_uniprot="P09651"):
    """List of (train, test) positional indices. random: KFold over records, so a sequence can be in train and test
    at other conditions. variant: GroupKFold over the A1-LCD records by variant; test = held-out variants only,
    train = the other variants plus all other records (FUS, TDP-43)."""
    N = len(records)
    if scheme == "random":
        return list(KFold(n_splits, shuffle=True, random_state=0).split(np.arange(N)))
    if scheme != "variant":
        raise ValueError(scheme)
    a1 = np.flatnonzero(records.uniprot.to_numpy() == variant_uniprot)
    rest = np.setdiff1d(np.arange(N), a1)
    groups = records.seq_id.to_numpy()[a1]
    return [(np.concatenate([rest, a1[tr]]), a1[te]) for tr, te in GroupKFold(n_splits).split(a1, groups=groups)]


def metrics(records, oof, by=None, scan_cols=SCAN):
    """RMSE and median within-scan Spearman rho (scans with >= 5 records) of the seed-averaged out-of-fold `oof`.
    `by`: a records column (e.g. "uniprot") for one row per group. rho is not meaningful for sequence-only runs."""
    D = oof.join(records[list(dict.fromkeys(list(scan_cols) + ([by] if by else [])))])

    def one(g):
        v = [spearmanr(h.y, h.pred)[0] for _, h in g.groupby(list(scan_cols))
             if len(h) >= 5 and h.y.nunique() > 2 and h.pred.nunique() > 1]
        v = [x for x in v if np.isfinite(x)]
        return pd.Series({"n": len(g), "rmse": float(np.sqrt(((g.pred - g.y) ** 2).mean())),
                          "rho": float(np.median(v)) if v else np.nan, "n_scans": len(v)})
    return one(D) if by is None else pd.DataFrame({k: one(g) for k, g in D.groupby(by)}).T


def run(records, X_seq, scheme="random", model="attn", seeds=range(5), seq_only=False, use_dir=False, epochs=300):
    """Out-of-fold predictions averaged over seeds, as a DataFrame (y, pred) over the test records of all folds.
    X_seq = (emb, comp): row-aligned with `records`; emb the ESM-C embedding of the record's sequence (look it up by
    `seq_id`), comp = composition(sequence). model: "attn" | "mlp"; seq_only zeroes every condition token;
    use_dir weights the loss by LDS (attention + DIR)."""
    emb, comp = np.asarray(X_seq[0], float), np.asarray(X_seq[1], float)
    y = records[TARGET].to_numpy(np.float32)
    P = np.full((len(seeds), len(records)), np.nan)
    for k, (tr, te) in enumerate(make_folds(records, scheme)):
        X, G = protein_features(emb, comp, tr), condition_tokens(records, tr, seq_only)
        for j, s in enumerate(seeds):
            P[j, te] = fit_predict(model, X[tr], [g[tr] for g in G], y[tr], X[te], [g[te] for g in G],
                                   1000 * k + s, use_dir, epochs)
    hit = ~np.isnan(P[0])
    return pd.DataFrame({"y": y[hit], "pred": P[:, hit].mean(0)}, index=records.index[hit])


# Usage (emb: one ESM-C vector per record, e.g. emb = np.stack([E[s] for s in R.seq_id]); seqs likewise):
#   R = load_records("data/protein_csat/records.tsv"); comp = np.stack([composition(seqs[s]) for s in R.seq_id])
#   oof = run(R, (emb, comp), scheme="variant", model="attn"); print(metrics(R, oof, by="uniprot"))

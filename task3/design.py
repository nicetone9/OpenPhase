"""Task 3 reference implementation: condition-guided sequence perturbation (Methods, "Task 3").
Pipeline: Atlas map points u with outcome y -> conditional denoising score matching of an energy E(u | y or null)
-> guided density pi_w(u | y) on a G x G grid, optionally restricted to a neighbourhood Omega or a condition contour
Gamma_c* -> sampled map location -> K nearest records give an anchor sequence and a target embedding -> stepwise
substitutions proposed by ESM-C, chosen by embedding distance and CALVADOS 2 stickiness.
Inputs: standardised 2-D map coordinates, labels, per-record condition values and sequence embeddings; ESM-C proposals,
the embedding function and the CALVADOS 2 lambda table are injected. Not included: evaluation (FINCHES, FuzDrop,
metapredict, CALVADOS 2 slab simulations), plotting, map and embedding construction. Needs numpy, torch (CPU is enough)."""
import math

import numpy as np
import torch
from torch import nn

AA = "ACDEFGHIKLMNPQRSTVWY"
NULL = 2  # label id of the null outcome; outcomes keep ids 0 and 1


# ------------------------------------------------------------------ 1. energy model on the Atlas map
class EnergyNet(nn.Module):
    """E_theta(u | label) on the 2-D map; label 0/1 = outcome, NULL = all records pooled (E_n).
    Random Fourier features (scale tied to sigma) counter the low-frequency bias of a plain MLP."""

    def __init__(self, sigma=0.16, width=128, depth=3, n_fourier=32, label_dim=16):
        super().__init__()
        gen = torch.Generator().manual_seed(7)
        self.register_buffer("B", torch.randn(2, n_fourier, generator=gen) * 2 * math.pi / (6 * sigma))
        self.emb = nn.Embedding(3, label_dim)
        layers, d = [], 2 + 2 * n_fourier + label_dim
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, u, label):
        ph = u @ self.B
        return self.mlp(torch.cat([u, ph.sin(), ph.cos(), self.emb(label)], 1)).squeeze(-1)

    def score(self, u, label, create_graph=False):
        """-grad_u E_theta(u | label)."""
        u = u.detach().requires_grad_(True)
        return -torch.autograd.grad(self(u, label).sum(), u, create_graph=create_graph)[0]


def fit_dsm(u, y, sigma=0.16, q=0.15, steps=4000, batch=512, lr=2e-3, seed=0):
    """Conditional denoising score matching (Eq. task3-dsm): u_tilde = u + sigma*eta, target (u - u_tilde)/sigma^2 = -eta/sigma;
    the outcome y is replaced by NULL with probability q. u: [N, 2] map coordinates, y: [N] in {0, 1}.
    The loss carries a constant factor sigma^2, as in the source (which also keeps the best checkpoint on a 10% hold-out)."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    u, y = torch.as_tensor(u, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long)
    net = EnergyNet(sigma)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.05 * lr)
    for _ in range(steps):
        b = torch.randint(len(u), (min(batch, len(u)),), generator=g)
        lab, eta = y[b].clone(), torch.randn(len(b), 2, generator=g)
        lab[torch.rand(len(b), generator=g) < q] = NULL
        s = net.score(u[b] + sigma * eta, lab, create_graph=True)
        loss = sigma**2 * ((s + eta / sigma) ** 2).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
    return net.eval()


# ------------------------------------------------------------------ 2. guided density on a grid, constraints, sampling
def grid_axes(u, G=160, margin=1.12):
    """Axes of a square G x G window covering all map points u [N, 2] (margin x the half range)."""
    c, half = (u.min(0) + u.max(0)) / 2, (u.max(0) - u.min(0)).max() / 2 * margin
    return np.linspace(c[0] - half, c[0] + half, G), np.linspace(c[1] - half, c[1] + half, G)


def _grid_points(gx, gy):
    return np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)  # row-major in [iy, ix]


@torch.no_grad()
def grid_energies(net, gx, gy):
    """{0: E_0, 1: E_1, 'n': E_n} on the grid, each [len(gy), len(gx)]."""
    P, out = torch.as_tensor(_grid_points(gx, gy), dtype=torch.float32), {}
    for key, lab in ((0, 0), (1, 1), ("n", NULL)):
        e = [net(P[i:i + 8192], torch.full((len(P[i:i + 8192]),), lab)) for i in range(0, len(P), 8192)]
        out[key] = torch.cat(e).numpy().astype(np.float64).reshape(len(gy), len(gx))
    return out


def grid_density(E, y, w=4.0, T=0.5, mask=None):
    """pi_S(u | y) on the grid (Eq. task3-constraint), summing to 1: proportional to
    1[u in S] exp[-(E_n + w (E_y - E_n)) / T]. w = 0 is the unguided density; mask (S) = None means all cells."""
    U = (E["n"] + w * (E[y] - E["n"])) / T
    p = np.exp(-(U - (U.min() if mask is None else U[mask].min())))
    p = p if mask is None else p * mask
    return p / p.sum()


def neighbourhood_mask(gx, gy, ref_xy, h):
    """Omega: grid cells within distance h of any reference record (ref_xy [M, 2])."""
    P = _grid_points(gx, gy)
    d = np.concatenate([np.linalg.norm(P[i:i + 2048, None] - ref_xy[None], axis=-1).min(1) for i in range(0, len(P), 2048)])
    return (d <= h).reshape(len(gy), len(gx))


def kernel_condition_field(gx, gy, xy, values, bandwidth=0.16, min_mass=3.0, max_dist=None):
    """c_hat(u): Gaussian-kernel weighted mean of a condition over the records that have it measured, on the grid.
    `values` are in the scale in which c* is stated (e.g. log10(1 + mM salt)); NaN = not measured.
    Returns (c_hat, ok); ok marks cells with kernel mass >= min_mass (and a record within max_dist, if given)."""
    values = np.asarray(values, float)
    xy, v = xy[np.isfinite(values)], values[np.isfinite(values)]
    P = _grid_points(gx, gy)
    mass, num, near = (np.zeros(len(P)) for _ in range(3))
    for i in range(0, len(P), 256):
        d2 = ((P[i:i + 256, None] - xy[None]) ** 2).sum(-1)
        w = np.exp(-d2 / (2 * bandwidth**2))
        mass[i:i + 256], num[i:i + 256], near[i:i + 256] = w.sum(1), w @ v, np.sqrt(d2.min(1))
    ok = mass >= min_mass if max_dist is None else (mass >= min_mass) & (near <= max_dist)
    return (num / np.maximum(mass, 1e-12)).reshape(len(gy), len(gx)), ok.reshape(len(gy), len(gx))


def contour(gx, gy, field, level, ok=None):
    """Level set {field = level} traced through the grid cells (marching squares): segment end points (a, b), each [n, 2].
    Only cells whose four corners are in `ok` are used."""
    f, (X, Y) = field - level, np.meshgrid(gx, gy)
    lo, hi = slice(None, -1), slice(1, None)
    corner = [(lo, lo), (lo, hi), (hi, hi), (hi, lo)]  # cell corners (i, j), (i, j+1), (i+1, j+1), (i+1, j)
    v, xy = [f[s] for s in corner], [np.stack([X[s], Y[s]], -1) for s in corner]
    cross, pts = [], []
    for e in range(4):  # edge e joins corners e and e+1; linear interpolation of the zero crossing
        fa, fb = v[e], v[(e + 1) % 4]
        cross.append((fa > 0) != (fb > 0))
        pts.append(xy[e] + (fa / np.where(fa == fb, 1.0, fa - fb))[..., None] * (xy[(e + 1) % 4] - xy[e]))
    n_c = sum(x.astype(int) for x in cross)
    if ok is not None:
        n_c = np.where(np.logical_and.reduce([ok[s] for s in corner]), n_c, 0)
    A, B = [], []
    for a in range(4):  # cells crossed twice: one segment between the two crossed edges
        for b in range(a + 1, 4):
            m = cross[a] & cross[b] & (n_c == 2)
            A.append(pts[a][m])
            B.append(pts[b][m])
    m4 = n_c == 4  # saddle cells: one fixed resolution (edges 0-1 and 2-3)
    return np.concatenate(A + [pts[0][m4], pts[2][m4]]), np.concatenate(B + [pts[1][m4], pts[3][m4]])


def _interp(gx, gy, Z, P):
    """Bilinear interpolation of a grid Z [len(gy), len(gx)] at points P [n, 2]."""
    fx, fy = (P[:, 0] - gx[0]) / (gx[1] - gx[0]), (P[:, 1] - gy[0]) / (gy[1] - gy[0])
    j, i = np.clip(fx.astype(int), 0, len(gx) - 2), np.clip(fy.astype(int), 0, len(gy) - 2)
    tx, ty = fx - j, fy - i
    return Z[i, j] * (1 - ty) * (1 - tx) + Z[i, j + 1] * (1 - ty) * tx + Z[i + 1, j] * ty * (1 - tx) + Z[i + 1, j + 1] * ty * tx


def sample_locations(gx, gy, pi, n, rng, contour_segments=None):
    """Draw n map positions from the grid density pi (masked for an area constraint), exactly and without chains.
    Area: cells with probability pi, uniform jitter inside the cell. Contour (a, b) from `contour`: segments with
    probability length x pi(midpoint), uniform along the segment (arc length)."""
    if contour_segments is None:
        iy, ix = np.unravel_index(rng.choice(pi.size, n, p=pi.ravel()), pi.shape)
        return np.stack([gx[ix] + (rng.random(n) - 0.5) * (gx[1] - gx[0]), gy[iy] + (rng.random(n) - 0.5) * (gy[1] - gy[0])], 1)
    a, b = contour_segments
    wgt = np.linalg.norm(b - a, axis=1) * _interp(gx, gy, pi, (a + b) / 2)
    k = rng.choice(len(a), n, p=wgt / wgt.sum())
    return a[k] + rng.random((n, 1)) * (b[k] - a[k])


# ------------------------------------------------------------------ 3. anchor, target embedding and radius
def anchor_and_target(records_xy, embeddings, u, K=15, seq_ids=None, renorm=True):
    """K records nearest to the map location u, Gaussian kernel weights (bandwidth 0.25 x distance to the 5th neighbour).
    embeddings[i] is the embedding of record i's sequence (unit norm assumed; renorm re-normalises the weighted mean);
    records with the same seq_ids[i] pool their weights. Returns (index of a record carrying the anchor sequence, i.e. the
    one with the largest total weight; target embedding; neighbour indices; weights)."""
    d = np.linalg.norm(records_xy - u, axis=1)
    nn_ = np.argsort(d, kind="stable")[:K]
    h = max(d[nn_][min(4, K - 1)], 1e-8) * 0.25
    w = np.exp(-0.5 * (d[nn_] / h) ** 2)
    w /= w.sum()
    total, first = {}, {}
    for i, s, wi in zip(nn_, nn_ if seq_ids is None else np.asarray(seq_ids)[nn_], w):
        total[s] = total.get(s, 0.0) + wi
        first.setdefault(s, i)
    target = w @ embeddings[nn_]
    return int(first[max(total, key=total.get)]), (target / np.linalg.norm(target) if renorm else target), nn_, w


def trust_radius(target, anchor_emb, atlas_emb, variant_embs):
    """delta = min(distance from the target to its 5th-nearest Atlas sequence, largest distance from the anchor to its
    natural variants). The source script measures the first term from the anchor embedding instead of the target."""
    d5 = np.sort(np.linalg.norm(atlas_emb - target, axis=1))[4]
    vmax = np.linalg.norm(variant_embs - anchor_emb, axis=1).max() if len(variant_embs) else d5
    return float(min(d5, vmax))


# ------------------------------------------------------------------ 4. stepwise substitution (Eq. task3-decode)
def total_stickiness(x, lam):
    """Lambda(x): sum of the CALVADOS 2 stickiness (lambda) over the residues; lam maps amino acid -> lambda."""
    return sum(lam[a] for a in x)


def esmc_proposer(n_sites=48, tau=3.0, p_min=0.002, device="cpu", seed=0):
    """Return propose(x, frozen) -> candidate set C_k: single substitutions of x from the ESM-C masked language model.
    At n_sites random free positions (masked together) one residue is drawn from the model distribution (original
    excluded, probability >= p_min) and kept if log p(new)/p(old) >= -tau. Needs the `esm` package and ESM-C weights."""
    from esm.models.esmc import EsmcForMaskedLM, EsmcTokenizer  # lazy import
    model = EsmcForMaskedLM.from_pretrained("biohub/ESMC-600M").to(device).eval()
    tok = EsmcTokenizer()
    ids = torch.tensor([tok.convert_tokens_to_ids(a) for a in AA], device=device)
    mask_id = tok.mask_token_id if getattr(tok, "mask_token_id", None) is not None else 32
    rng = np.random.default_rng(seed)

    @torch.inference_mode()
    def propose(x, frozen=()):
        free = [i for i in range(len(x)) if i not in frozen]
        sites = rng.choice(free, min(n_sites, len(free)), replace=False)
        enc = {k: t.to(device) for k, t in tok([x], return_tensors="pt", padding=True).items()}
        pos = torch.as_tensor(sites, device=device) + 1  # +1: start token
        enc["input_ids"][0, pos] = mask_id
        pr = torch.softmax(model(**enc).logits[0, pos][:, ids].float(), -1).cpu().numpy().astype(np.float64)
        out = []
        for s, p in zip(sites, pr):
            p, old = p / p.sum(), AA.index(x[s])
            q = np.where(p >= p_min, p, 0.0)
            q[old] = 0.0
            if q.sum() > 0:
                new = rng.choice(20, p=q / q.sum())
                if math.log(p[new]) - math.log(p[old]) >= -tau:
                    out.append(x[:s] + AA[new] + x[s + 1:])
        return out

    return propose


def propose_and_step(x, target, delta, s_y, propose, embed, stickiness, frozen=(), exclude=()):
    """One step x_k -> x_{k+1} of Eq. task3-decode; None if no candidate is admissible. Call repeatedly, adding each
    edited position to `frozen` (the source edits a position at most once). propose(x, frozen) -> candidate set C_k
    (see esmc_proposer); embed(list[str]) -> [n, d] in the space of the Atlas embeddings; stickiness(str) -> Lambda;
    s_y = +1 (promote) or -1 (suppress). With D(x) = ||embed(x) - target||: if D(x_k) > delta take the candidate with the
    smallest D, else among candidates with D <= delta the one maximising s_y [Lambda(x') - Lambda(x_k)].
    exclude: known sequences."""
    cands = [c for c in propose(x, frozen) if c not in exclude]
    if not cands:
        return None
    D = lambda seqs: np.linalg.norm(np.asarray(embed(seqs)) - target, axis=1)
    d = D(cands)
    if D([x])[0] > delta:
        return cands[int(np.argmin(d))]
    ok = np.flatnonzero(d <= delta)
    if len(ok) == 0:
        return None
    gain = [s_y * (stickiness(cands[i]) - stickiness(x)) for i in ok]
    return cands[ok[int(np.argmax(gain))]]

# Task 2: phase diagram inference

From the measured points of one phase diagram, infer where a system phase separates over two condition axes, and the phase boundary. The first axis is the protein concentration, ξ = log<sub>10</sub>[protein] (µM).

The outcomes t = 2y − 1 are fitted with a Gaussian process whose mean is a physical trend, a saturation concentration along ξ:

```
f ~ GP(m, k),    m(c) = κ [ξ − b − γ g(c)]
```

The shape g depends on the second axis: a Flory–Huggins reduced temperature from FINCHES interaction energies for ionic strength, pH and temperature, a re-entrant bell around protein–RNA charge balance for an RNA axis, and ramps for salt screening and crowders. The trend and kernel parameters are chosen on a grid by the closed-form leave-one-out error; the region is f̂ > 0 and its edge f̂ = 0 is the boundary. γ = 0 (`g=None`) is the control without a physical shape.

```python
from phase_diagram import g_rna, BETAS_RNA, fit_diagram, boundary, half_split_auroc

c = ...                                    # (n, 2): log10 protein (µM), log10 RNA (µM)
y = ...                                    # n outcomes, 1 = phase separation
model = fit_diagram(c, y, g=g_rna(Z=net_charge, n_nt=50), betas=BETAS_RNA)
edge = boundary(model)                     # points of the contour f̂ = 0
half_split_auroc(c, y, g=g_rna(net_charge, 50), betas=BETAS_RNA)   # refit on half the points, AUROC on the rest
```

`g_tau` takes a table of FINCHES interaction energies (`load_eps_table`); computing them is outside this module. Run from this folder.

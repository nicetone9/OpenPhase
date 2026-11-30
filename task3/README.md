# Task 3: sequence design

Propose sequences for a target outcome under target conditions. The Atlas records are too few and too clustered to learn p(x | y, c) from scratch, so a design starts from a measured protein and edits it. Run from this folder.

1. **Energy on the map** (`fit_dsm`). Conditional denoising score matching on the two-dimensional Atlas coordinates gives an energy for each outcome and one for all records (the outcome is dropped with probability 0.15).
2. **Sample a location** (`grid_density`, `sample_locations`). The density π<sub>w</sub>(u | y) ∝ exp[−(E<sub>n</sub> + w (E<sub>y</sub> − E<sub>n</sub>)) / T] on a grid is restricted to a neighbourhood of chosen records (`neighbourhood_mask`) or to the contour where a kernel estimate of a condition equals its target value (`kernel_condition_field`, `contour`).
3. **Anchor and target** (`anchor_and_target`, `trust_radius`). The nearest records of the location give an anchor sequence and a target embedding, with a trust radius around it.
4. **Substitutions** (`esmc_proposer`, `propose_and_step`). ESM-C proposes single substitutions; far from the target the one closest to it is taken, inside the radius the one that most raises (or lowers) the CALVADOS 2 stickiness.

```python
from design import fit_dsm, grid_axes, grid_energies, grid_density, sample_locations

net = fit_dsm(u, y)                                         # u: map coordinates, y: outcomes
gx, gy = grid_axes(u)
pi = grid_density(grid_energies(net, gx, gy), y=1, w=4.0, T=0.5)
loc = sample_locations(gx, gy, pi, n=600, rng=np.random.default_rng(0))
```

The embedding function and the stickiness table are passed in. Evaluation with FINCHES, FuzDrop and CALVADOS 2 slab simulations is not part of this module.

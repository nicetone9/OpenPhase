<p align="center">
  <a href="https://nicetone9.github.io/OpenPhase/"><img src="assets/openphase-main.webp" alt="OpenPhase: from a system and its conditions to prediction, phase diagram and sequence design" width="100%"></a>
</p>

# OpenPhase

An atlas of biomolecular phase-separation experiments, and three tasks defined on it.

**[Explore OpenPhase: interactive Atlas, data and design](https://nicetone9.github.io/OpenPhase/)**

## Atlas

<p align="center"><img src="assets/atlas.png" alt="The OpenPhase Atlas of single-protein phase-separation experiments" width="100%"></p>

11,439 *in vitro* records of single-protein systems from 419 publications, compared by a weighted distance over protein, nucleic acid, conditions and buffer, and embedded in two dimensions. Details and code: [`atlas/`](atlas/README.md).

## Tasks

| Task | Given → predicted | Folder |
|---|---|---|
| 1 Outcome prediction | system, conditions → phase outcome (class or C<sub>sat</sub>) | [`task1/`](task1/README.md) |
| 2 Phase diagram | system, outcome → conditions | [`task2/`](task2/README.md) |
| 3 Sequence design | outcome, conditions → sequence | [`task3/`](task3/README.md) |

## Repository

```
atlas/      block distance, map, neighbour statistics
task1/      outcome prediction: classification and C_sat regression
task2/      phase diagram inference
task3/      sequence design
data/       records by system
records_space/   the explorer
```

Code: MIT ([LICENSE](LICENSE)). The source resources of the data have different licences, see [`data/`](data/README.md). Please cite this repository; the manuscript is in preparation.

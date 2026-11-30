# Atlas

A map of phase-separation experiments. A record is one experiment: a protein, an optional nucleic acid, the conditions and the outcome. Records are compared by a weighted distance over four blocks:

| Block | Weight | Content |
|---|---:|---|
| P protein | 0.40 | ESM-C embedding (layer 18, mean over residues, PCA 64), cosine distance |
| N nucleic acid | 0.15 | class, name classes, length, concentration, ratio, sequence and fold features |
| C conditions | 0.35 | protein concentration, pH, temperature, salts, crowders |
| B buffer and additives | 0.10 | buffer families, additive classes |

```
d(r, s) = 0.40 d_P + 0.15 d_N + 0.35 d_C + 0.10 d_B
```

A value that both records report contributes its scaled difference, a value only one reports contributes 0.5 and a value neither reports contributes 0, so a missing value is a state of the record and is not imputed. Outcomes, sources and publications are not inputs; they annotate the map.

## Use

Run from the repository root with `PYTHONPATH=.:atlas`.

```python
import pandas as pd
from openphase_systems import load_all
from atlas import distance_matrix, embed, knn, agreement

records = pd.concat(load_all().values(), ignore_index=True)    # the 11,439 records
D = distance_matrix(records, esmc, seq_row)                    # records x records
xy = embed(D)                                                  # t-SNE, initialised from UMAP
agreement(knn(D, 15), records["paper"])                        # neighbour agreement and its chance level
```

`esmc` holds the ESM-C embeddings of the construct sequences (one row per sequence) and `seq_row` the row for each record (−1 if none). The tables in `data/` do not contain sequences, so the embeddings come from you.

The distance matrix is records × records (about 0.5 GB for the Atlas), so run it on a compute node. The same steps from the command line:

```
python atlas/atlas.py --esmc esmc.npy --seq-row seq_row.npy --out atlas_coords.tsv
```

`knn`, `agreement` and `label_sharing_auroc` give the neighbour statistics; weights of 0 drop a block (`P` = 0 is the condition view). The published map is shown in the [explorer](https://nicetone9.github.io/OpenPhase/records_space/).

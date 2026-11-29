# Voronoi interface damage

Processed graph dataset for all three fiber-composite examples: [10.5281/zenodo.24659028](https://doi.org/10.5281/zenodo.24659028).

This reproduces the full-descriptor F_w_Cij model used for the fiber-composites stiffness/strength figure. Supply the 400-SVE dataset/v*/m*/ tree with SVE*.csv node tables and AllFld_SVE.csv responses. Original edge CSV contents are not consumed: the model used undirected 10-NN centroid graphs, bounded by available nodes, with distance and local Cartesian attributes.

The verified historical 16-column input layout is used. The branch's all_g5 runner was a three-feature ablation. Verified saved head widths are [265,128], whereas the manuscript text lists [256,126]; the saved configuration is preserved here.

The bundled permutation gives 360/20/20 samples. Historical all-sample min/max scaling is retained. Strength outputs preserve the archive's 1e10 conversion. Heads are Nfstrength, Sfstrength, Beta, C11, C12, C22, C33; Beta has zero objective weight and no accuracy claim.

    python examples/mechanics/fiber_composites/voronoi_damage/run.py prepare --data-root /data/voronoi/dataset --out /work/voronoi_prepared
    python examples/mechanics/fiber_composites/voronoi_damage/run.py train --prepared /work/voronoi_prepared/prepared.pt --device cuda --out /work/voronoi_fit
    python examples/mechanics/fiber_composites/voronoi_damage/run.py evaluate --prepared /work/voronoi_prepared/prepared.pt --checkpoint /work/voronoi_fit/final.pt --out /work/voronoi_eval

The recipe uses PNA 3x256, shared 2x64, ReLU, equal Huber weights across six active heads, batch 20, 60 epochs and AdamW at 1e-5 with plateau floor 1e-7. Legacy evaluation supports the external F_w_Cij.pk.

## Input layout

Current dataset CSVs use a revised feature order. The default
--feature-layout revised maps columns to the trained paper layout:
[0,1,2,0,4,13,14,15,5,6,7,9,11,10,12,8]. This intentionally preserves the
historical duplicated centroid-x input and omission of the revised perimeter
column. For original old_dataset CSVs, use --feature-layout paper; the loader
checks the duplicate coordinate before accepting that layout. This is part
of saved-model compatibility, not a claim that the duplication is necessary.
The prepared artifact records the layout and mapping.
## Historical Figure 14 operations

Normal evaluation uses each distinct stiffness head and reference-first R2.
Two operations in the original plot code explain its printed labels: the
normalized C11 output was rescaled with each of the four stiffness targets'
minima/ranges, and pooled Nf/Sf strength R2 reversed the reference and prediction
arguments. Beta was not included. These operations reproduce the figure but
are not the correct model evaluation.

Add --publication-diagnostics to test evaluation to save those operations in a
separate, explicitly labeled publication_diagnostics.json alongside the correct
metrics.json. They never change predictions or the training objective.

## Citation

- Erdem Caliskan, Reza Abedi, and Massimiliano Lupo Pasini. “Graph neural networks for mechanical property prediction of 2D fiber composites.” *Materials & Design*, 257, article 114500 (2025). [DOI: 10.1016/j.matdes.2025.114500](https://doi.org/10.1016/j.matdes.2025.114500)

See [all references](../../REFERENCES.md) and [BibTeX](../../references.bib).

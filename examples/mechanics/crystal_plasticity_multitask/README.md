# Shared multitask crystal-plasticity model

Dataset: [10.5281/zenodo.19041349](https://doi.org/10.5281/zenodo.19041349).

Sources are cp2d_paper (a7b644b) and the historical mtl_shared_img run. Supply 7,650 trusted graph-dictionary .pt files under /data/cp/graphs and matching /data/cp/y_labels.csv, or pass --labels-csv explicitly. The loader checks named scalar columns.

The bundled parent-SVE split gives 6,630/510/510 graphs and keeps all spatial partitions of a parent together. Historical seed-42 source ordering within parent/partition is preserved. Node features are scalar-first Bunge quaternions, phase, size and true volume fraction. Directed edges carry angle then canonical relative quaternion; raw distance attributes are ignored.

    python examples/mechanics/crystal_plasticity_multitask/run.py prepare --data-root /data/cp --out /work/cp_prepared
    python examples/mechanics/crystal_plasticity_multitask/run.py train --prepared /work/cp_prepared/prepared.pt --device cuda --out /work/cp_fit
    python examples/mechanics/crystal_plasticity_multitask/run.py evaluate --prepared /work/cp_prepared/prepared.pt --checkpoint /work/cp_fit/final.pt --out /work/cp_eval

Historical code fits standardization on all graphs, although the paper describes training-only target statistics. Default --normalization historical reproduces the executed code. Prepare --normalization train-only is a separately labeled corrected protocol, requiring retraining; it cannot replay the historical checkpoint.

PNA 4x96 with shared 2x96 and [128,64] heads predicts two 24-point curves plus ten scalars. Activation is LeakyReLU slope .01, pooling is mean, and twelve Huber head losses have equal weight. AdamW starts at 5e-4, plateau floor is 1e-5, batch size is 256, maximum duration is 300 epochs and stopping patience is 80. The original canonical model is final/early-stop epoch 208, not minimum validation loss.

Legacy evaluation adds --legacy and the external mtl_shared_img.pk. Strict mapping accounts for old parameterless-dropout indices. Evaluation reports physical per-head errors, curve peak-normalized RMSE and volume-fraction/partition strata.
## Published Table 3 curve diagnostic

The executed Table 3 output comes from a second checkpoint, mtl_shared at
epoch 299, with the same architecture and optimizer settings. Its historical
graph split stratifies by partition and nominal volume fraction using one
seed-0 generator after the seed-42 source permutation. It gives
6,885/381/384 graphs and permits parent overlap across splits. Prepare and fit
this explicit alternative with:

    python examples/mechanics/crystal_plasticity_multitask/run.py prepare --data-root /data/cp --cp-split graph-stratified --out /work/cp_graph_prepared
    python examples/mechanics/crystal_plasticity_multitask/run.py train --prepared /work/cp_graph_prepared/prepared.pt --device cuda --out /work/cp_graph_fit
    python examples/mechanics/crystal_plasticity_multitask/run.py evaluate --prepared /work/cp_graph_prepared/prepared.pt --checkpoint /work/cp_graph_fit/final.pt --subset val-test --publication-diagnostics --out /work/cp_table3

The table ranks all 765 validation/test graphs by joint RMSE over both
24-point stress curves, selects the worst five, and pools their 120 points
per direction. Its peak normalization divides the pooled RMSE by the maximum
reference stress in that direction. This is a posthoc diagnostic, not a
full-test generalization score or a selection criterion. The normal test
evaluation remains the default. The notebook's later worst-100 source edit
does not reproduce its saved Table 3 output.

Use external mtl_shared_epoch_299.pk with --legacy for the original graph
split; use mtl_shared_img for the default parent-SVE split. Recognized archival
checkpoint hashes are checked against the expected split. Table 2's exact
conditional aggregation has not been established: the parent-SVE validation
plus test population reproduces nine of ten printed pooled scalar R2 values.
Do not present this unresolved table mapping as exact reproduction.

## Citation

- Erdem Caliskan, Anik Das Anto, Massimiliano Lupo Pasini, Stephanie TerMaath, and Reza Abedi. “Multitask graph neural networks for elastoplastic response prediction in dual-phase polycrystals.” *Journal of Materials Science: Materials Theory*, 10(1), article 8 (2026). [DOI: 10.1186/s41313-026-00079-3](https://doi.org/10.1186/s41313-026-00079-3)

See [all references](../REFERENCES.md) and [BibTeX](../references.bib), including the related dissertation.

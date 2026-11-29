# Phase-field bulk damage

Processed graph dataset for all three fiber-composite examples: [10.5281/zenodo.24659028](https://doi.org/10.5281/zenodo.24659028).

Supply Gao Dataset A's Vf50_R4 directory with 0.5_4.0_1 through 0.5_4.0_1000, each containing trusted geometry.th and max_f.th tensors. OpenCV extracts 25 centroids. Directed 5-NN edges carry inverse distance and local Cartesian coordinates.

The paper's plotted checkpoint is pf_82_test_set. Despite its name, its cached data and plotted reference targets verify ascending-ID membership: 1-800 fitting, 801-900 validation, 901-1000 test. A later loader's intended Gao-official-test reordering was not the executed checkpoint partition.

Historical scaling uses all 1,000 responses: minimum 2866.879638671875, range 906.0439453125. This is not training-only normalization. Evaluation returns physical peak-load errors.

    python examples/mechanics/fiber_composites/phase_field_damage/run.py prepare --data-root /data/Vf50_R4 --out /work/pfd_prepared
    python examples/mechanics/fiber_composites/phase_field_damage/run.py train --prepared /work/pfd_prepared/prepared.pt --device cuda --out /work/pfd_fit
    python examples/mechanics/fiber_composites/phase_field_damage/run.py evaluate --prepared /work/pfd_prepared/prepared.pt --checkpoint /work/pfd_fit/final.pt --out /work/pfd_test

Use evaluate --subset val-test for the combined 200-sample parity-plot population. Default evaluation uses the 100-sample test subset. Add --legacy with the external pf_82_test_set.pk for saved-weight replay.

The model is PNA 4x196, shared 2x5, heads [78,91,165,163], ReLU, MSE, batch 16 and 50 epochs. AdamW starts at 1e-4; the plotted run's plateau floor is 1e-6, different from an earlier HPO script.

## Citation

- Erdem Caliskan, Reza Abedi, and Massimiliano Lupo Pasini. “Graph neural networks for mechanical property prediction of 2D fiber composites.” *Materials & Design*, 257, article 114500 (2025). [DOI: 10.1016/j.matdes.2025.114500](https://doi.org/10.1016/j.matdes.2025.114500)

See [all references](../../REFERENCES.md) and [BibTeX](../../references.bib).

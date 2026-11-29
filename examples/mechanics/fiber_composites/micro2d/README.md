# Micro2D effective stiffness

Processed graph dataset for all three fiber-composite examples: [10.5281/zenodo.24659028](https://doi.org/10.5281/zenodo.24659028).

This is the selected VoidSmall PNA from the 2025 fiber-composites paper, based on JMADE-2025 (97ca225) and the new_2d checkpoint used by the executed Table 2 postprocessor.

Input is the trusted VoidSmall_data_C_coefs_diff.pkl export: 9,974 dictionaries containing centroids and a 6-by-4 C_coefs_diff target. Older VoidSmall_data.pkl exports are not interchangeable. Six contrasts give 59,844 graphs with four differential-effective-medium residual coefficients, ordered C11, C12, C22, C33.

The original contiguous 53,859/2,992/2,993 split is preserved. Variants of one geometry can cross a split boundary; this is not a geometry-disjoint assessment. Node inputs are coordinates divided by 256 and log10 contrast in order [1,2,3,-1,-2,-3], corresponding to physical modulus ratios [10,100,1000,0.1,0.01,0.001]. Undirected 5-NN edges carry distance and local Cartesian coordinates.

    python examples/mechanics/fiber_composites/micro2d/run.py prepare --data-root /data/micro2d --out /work/micro2d_prepared
    python examples/mechanics/fiber_composites/micro2d/run.py train --prepared /work/micro2d_prepared/prepared.pt --device cuda --out /work/micro2d_fit
    python examples/mechanics/fiber_composites/micro2d/run.py evaluate --prepared /work/micro2d_prepared/prepared.pt --checkpoint /work/micro2d_fit/final.pt --out /work/micro2d_eval

The recipe uses PNA 3x32, shared 2x32, four width-32 head layers, tanh, MSE, AdamW and 100 epochs. Final weights are canonical; best_validation.pt is a separately named diagnostic. Residual-space metrics are labeled explicitly. Physical stiffness requires the matching per-specimen reference matrices.

## Physical stiffness reproduction

Convert the matching trusted full export once, outside the checkout:

    python examples/mechanics/fiber_composites/micro2d/prepare_physical_reference.py --source /data/VoidSmall_data_iso.pkl --residual-source /data/VoidSmall_data_C_coefs_diff.pkl --output /work/micro2d_physical.npz

Add --physical-reference /work/micro2d_physical.npz to prepare. This validates
the correspondence of residuals, centroids, FEM and DEM matrices, then stores
only the compact physical references in the prepared artifact. Evaluation
compares reconstructed predictions against raw FEM stiffness, not against
an inverse-transformed residual target.

The historical inverse fills the predicted off-diagonal residual symmetrically
before multiplying by C_DEM. The correction matrix itself need not be symmetric,
so this projection can introduce reconstruction error even for exact retained
residual components. It is preserved and labeled to reproduce the published
postprocessing, while normalized residual errors remain available separately.
## Published table and later encoding

The default --contrast-encoding published reproduces new_2d. The later
new_2d_rev model reverses only the contrast feature sign; prepare with
--contrast-encoding revised to reproduce that separate recipe. Physical target
slots and source identities retain the original physical ratio order in both
modes. A checkpoint must be paired with its own encoding.

For Table 2, prepare with the physical reference and published encoding, then:

    python examples/mechanics/fiber_composites/micro2d/run.py evaluate --prepared /work/micro2d_prepared/prepared.pt --checkpoint /work/micro2d_fit/final.pt --publication-diagnostics --out /work/micro2d_table2

The full test set contains 2,993 graphs. The table excludes the five variants
of the partial boundary geometry, leaving 498 complete geometries at each of
six modulus ratios (2,988 graphs). Its R2 is the mean of four component R2
values within each ratio; mean relative errors and componentwise maximum
relative errors are averaged separately. Both full-test metrics and the
separate table diagnostic are saved. External new_2d.pk replay adds --legacy.
Initial validation exports that labeled physical slots using the revised
input sign must be regenerated with prepare_physical_reference.py.

## Citation

- Erdem Caliskan, Reza Abedi, and Massimiliano Lupo Pasini. “Graph neural networks for mechanical property prediction of 2D fiber composites.” *Materials & Design*, 257, article 114500 (2025). [DOI: 10.1016/j.matdes.2025.114500](https://doi.org/10.1016/j.matdes.2025.114500)

See [all references](../../REFERENCES.md) and [BibTeX](../../references.bib), including the related dissertation.

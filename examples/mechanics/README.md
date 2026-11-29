# Mechanics paper examples

Five model examples use the currently installed HydraGNN and its public model factory. Historical research checkouts are not imported.

| Paper | Examples | Dataset DOI |
|---|---|---|
| 2D fiber composites (2025) | [Micro2D](fiber_composites/micro2d), [phase-field damage](fiber_composites/phase_field_damage), [Voronoi damage](fiber_composites/voronoi_damage) | [10.5281/zenodo.24659028](https://doi.org/10.5281/zenodo.24659028) |
| Multitask crystal plasticity (2026) | [Twelve-head PNA](crystal_plasticity_multitask) | [10.5281/zenodo.19041349](https://doi.org/10.5281/zenodo.19041349) |
| Fatigue localization and SVE maxima | [Joint GraphSAGE](fatigue_indicator_prediction) | [10.5281/zenodo.24629566](https://doi.org/10.5281/zenodo.24629566) |

Install HydraGNN and its PyG extensions following the root installation instructions. These examples also need NumPy, SciPy, scikit-learn and OpenCV (opencv-python-headless, for phase-field segmentation only). CPU and CUDA are supported. See the [tested environment](ENVIRONMENT.md) for the versions used during validation.

Supply existing data using --data-root. The examples do not download or upload data. Keep prepared data, checkpoints and run outputs outside the checkout. Each folder documents preparation, training, evaluation and optional historical checkpoint replay. Saved configurations, partitions, normalization, histories, predictions and digests distinguish a complete paper run from an --epochs smoke override.

The default recipes preserve verified historical behavior, including all-data normalization where used. Individual READMEs explain differences between manuscript text and executed settings. Exact saved-weight replay and agreement after retraining are separate checks; newer libraries and hardware may change trajectories.

Run the generated-data regression tests from the repository root:

    python -m pytest tests/test_mechanics_options.py tests/test_mechanics_examples.py tests/test_mechanics_fip_replay.py tests/test_mechanics_voronoi.py

These complement the repository's serial, MPI, optional-dependency and commit-hook suites.

## Publications and citations

Full author lists, publication metadata and the related dissertation are in
[References](REFERENCES.md), with reusable [BibTeX entries](references.bib).
The FIP manuscript is under review at the International Journal of Plasticity.

Micro2D defaults to the original published contrast encoding. CP2D provides
both the parent-SVE model and the graph-stratified model used for Table 3.
Optional --publication-diagnostics writes a separate publication_diagnostics.json:
Micro2D's complete-geometry table, CP2D's posthoc worst-five curve table, or
Voronoi's historical plotting operations. Ordinary metrics.json always keeps
the actual subset and correct prediction-to-target correspondence. See each
example's README for required preparation and evaluation flags.

## Factory options used by these examples

Architecture.initialization_seed defaults to 0, preserving existing model
initialization. An integer selects another seed; null lets the caller control
the RNG (used to retain FIP's recorded initialization order).

Architecture.sage_conv_dropout defaults to 0 and adds dropout immediately after
each SAGE convolution only when positive. It does not change the existing
global-attention dropout setting and is rejected for other model families.
The loss name huber uses delta 1; lrelu_001 selects LeakyReLU slope 0.01.
Existing loss and activation names retain their previous behavior.

Legacy PNA replay checks state keys and tensor shapes strictly after remapping;
it does not authenticate arbitrary legacy weights against the supplied dataset.
Use the documented paper inputs, splits and configurations when comparing with
the published numerical references. New training checkpoints additionally bind
the prepared-data digest and configuration.

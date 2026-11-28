# Fatigue localization and SVE maximum prediction

Code for *Extreme-value-aware graph surrogates for fatigue localization in
austenitic stainless steel*, by Erdem Caliskan, Anik Das Anto, Stephanie
TerMaath, Reza Abedi, and Massimiliano Lupo Pasini.

The GNN predicts grain fatigue responses and bulk mechanical quantities. The
extreme-value bridge estimates the SVE maximum from the predicted grain peaks.
The accompanying [dataset](https://doi.org/10.5281/zenodo.24629566) supplies
simulation inputs, fitted models, partitions, and numerical results. Code uses
BSD-3-Clause; the deposited simulation data use CC BY 4.0.

## Replay the models used in the main results

Install HydraGNN from this checkout with `python -m pip install -e .` in a
compatible scientific Python environment. The recorded versions are in
[reproducibility/requirements.txt](reproducibility/requirements.txt) and
[reproducibility/environment.json](reproducibility/environment.json). These
record the environment used, rather than prescribe a hardware-independent
installation. The recorded versions include Python 3.11.6, PyTorch 2.8.0,
PyTorch Geometric 2.6.1, NumPy 1.26.4, SciPy 1.14.1, and scikit-learn 1.5.1.

Extract these three data archives into a common data directory:

- `FIP_steel_graphs.zip`
- `FIP_models_and_partitions.zip`
- `FIP_fixed_joint_models.zip`

Keep the downloaded `FILE_MANIFEST.json` as the record of data identities and
checksums. Load only trusted, checksum-verified pickle and PyTorch files.
From the Git checkout root, set the data location and run:

```bash
export FIP_DATA_ROOT="/path/to/extracted data"
export FIP_DATA_MANIFEST="/path/to/downloaded/FILE_MANIFEST.json"
python examples/fip/replay_fixed_joint.py --repeat 0 --fold 0 --arm G --limit 2 --out check_G
python examples/fip/replay_fixed_joint.py --repeat 0 --fold 0 --arm GM --limit 2 --out check_GM
python examples/fip/replay_fixed_joint.py --repeat 0 --fold 0 --arm G --residual critical_treatment --limit 2 --out check_residual
```

In PowerShell, use `$env:FIP_DATA_ROOT = 'D:/data'` and
`$env:FIP_DATA_MANIFEST = 'D:/downloads/FILE_MANIFEST.json'`. Data can also be
extracted into the checkout; its root is the default data location.

`G` is the graph model used in the main results. `GM` uses mean aggregation.
The models were trained for 120 epochs at a constant learning rate; `best_joint`
selects the weights with minimum combined stopping loss. The seven architectures
share the same fold-specific preprocessing. Omit `--limit` for the entire fold.
Replay does not train or modify the supplied weights.

Replay compares predictions with the saved reference arrays and reports any
tail-membership differences caused by floating-point arithmetic near a threshold.
The published statistics use the deposited reference arrays. Residual replay
uses CPU encoder features and the corresponding reference G grain predictions.

For a new fit in a new output directory:

```bash
python examples/fip/train_fixed_joint.py --repeat 0 --fold 0 --arm G --device cuda --out new_G
```

This entrypoint implements the recorded initialization, minibatch permutations,
learning rate, and joint stopping loss. It writes `best_joint.pt`. The deposited
trajectories also contain `best_maximum.pt` and `final.pt` for the separate
weight-selection comparisons. Hardware and library differences can affect a rerun.

## Source organization

| Directory | Contents |
|---|---|
| [models/controlled](models/controlled) | Grain dataset, loss functions, training and model factory |
| [models/adaptive_repeated](models/adaptive_repeated) | Adaptive-training comparison over two five-fold repeats |
| [models/normalization_and_symmetry](models/normalization_and_symmetry) | Target normalization and FCC symmetry experiments |
| [models/split_evaluation](models/split_evaluation) | Single-partition and overlapping development-split assessments |
| [studies/maximum_prediction](studies/maximum_prediction) | Bridge, size baselines, tail fits and threshold comparisons |
| [studies/regression](studies/regression) | Direct SVE and grain-summary regressors |
| [studies/grain_localization](studies/grain_localization) | Critical-grain objectives and residual heads |
| [studies/connectivity](studies/connectivity) | Matched controls without neighbor messages |
| [studies/mechanics](studies/mechanics) | Mechanical predictions, model controls and regressors |
| [studies/uncertainty](studies/uncertainty) | Interval estimates and dropout calculations |
| [studies/aluminum](studies/aluminum) | True-response aluminum diagnostics and transfer to steel |
| [reproducibility](reproducibility) | Environment, source mapping and snapshot tools |

The fixed-model entrypoints and their numerical kernels are in this directory.
The two HydraGNN modifications enable configured SAGE dropout and its configuration
argument. [HydraGNN_core.patch](reproducibility/HydraGNN_core.patch) records them as
a zero-context patch; the branch preparation helper installs the full source files.

## Keep the evaluation protocols distinct

| Protocol | Scope and weight selection |
|---|---|
| Fixed-duration joint models | Main results; two five-fold repeats over 940 SVEs; 120 epochs; combined stopping loss |
| Adaptive repeated models | Separate 940-SVE comparison; learning-rate adaptation and direct-maximum stopping error |
| Split evaluations | A 47-SVE partition with repeated initializations, and ten overlapping 47-SVE development partitions |
| Connectivity controls | Separate 188-SVE single-partition comparison and repeated mechanical comparisons |
| Aluminum block maxima | Diagnostics using true grain responses; separate from predictive steel validation |

The fitted preprocessing and saved weights must belong to the same repeat and
fold. Do not combine results solely because model names are similar. The older
adaptive-model residual head is distinct from the fixed-duration G residual
replayed above. `replay_residual.py --check-only` verifies and strictly loads that
adaptive-model head using an explicit checkpoint checksum.

## Data locations and archive compatibility

Git source directories are organized by scientific purpose. Deposited file names
are stable data identifiers; renaming source does not rename the archive members.
[archive_paths.json](reproducibility/archive_paths.json) maps archived source
identifiers to the current Git files. The root `fip_release_paths.py` keeps code
resolution separate from data resolution and verifies provenance against actual
file bytes. Existing serialized `dataset.FIPDataset` and `dataset.FIPSplits`
identities are preserved.

For reorganized extracted data, `FIP_DATA_LAYOUT` can name a JSON mapping of
archive-relative names to paths within `FIP_DATA_ROOT`, for example:

```json
{"final_models": "models"}
```

The longest matching directory prefix or exact file key wins. Keep the downloaded
manifest unchanged. The data root and mapping can be used with fixed-model replay,
training, and adaptive residual `--check-only`. Relative mapping values cannot
escape the data root. `FIP_RELEASE_ROOT` remains a fallback data-root setting.

## Other analyses and exact archived execution

`FIP_analysis_results.zip` contains the numerical results and material deposited
instead of the compact journal supplement. The source under `studies/` preserves
the corresponding analyses. Several complete workflows require generated
intermediates that are not deposited, including residual feature caches. They
are not advertised as a tested end-to-end rerun of every manuscript analysis.

Full historical analyses use a separate writable workspace assembled from the
deposited **`FIP_code.zip`** and the required data archives. This preserves their
source checksums, relative paths, and model-version identities. Do not transplant
individual scripts into that workspace. The dispatcher verifies all extracted
members of the extracted code archive against the deposited ZIP, then launches its entrypoint in a fresh
Python process, independent of the Git checkout's import and data settings:

```bash
python examples/fip/run.py replay --show
python examples/fip/run.py replay --archive-workspace "/path/to/assembled snapshot" --archive-code "/path/to/FIP_code.zip" -- --help
```

`--show` lists the current source location without executing anything. Other
study names are listed by `python examples/fip/run.py --help`. Scripts without
an argument parser use their declared settings; some overwrite generated outputs
inside the writable archive workspace. Explicit training commands can start new
fits. Newly trained residual heads receive a new source-version identity and do
not replace the identity of a deposited checkpoint. The optional threshold
likelihood implementation requires a C++17 compiler.

For exact archived reproduction, use the deposited code snapshot. For the
maintained source layout, use this
[GitHub branch](https://github.com/ORNL/HydraGNN/tree/paper/fip-r2-release).
The dataset's `CITATION.bib` provides its BibTeX entry; the root `CITATION.cff`
cites upstream HydraGNN.

## Checks

```bash
python examples/fip/check_release.py --imports
python examples/fip/test_release_paths.py
python examples/fip/test_study_dispatch.py
python examples/fip/reproducibility/prepare_branch.py --verify-overlay
```

`FIP_CODE_MANIFEST.json` identifies the current source files and their checksums.
The downloaded `FILE_MANIFEST.json` identifies the separately frozen archive
members. Source aliases are accepted only when the current file also matches
its recorded digest; they do not disable integrity checks.

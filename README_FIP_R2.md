# Fatigue localization and SVE maximum prediction

This code accompanies *Extreme-value-aware graph surrogates for fatigue localization in austenitic stainless steel*, by Erdem Caliskan, Anik Das Anto, Stephanie TerMaath, Reza Abedi, and Massimiliano Lupo Pasini.

The release contains the graph model, fixed repeated-evaluation protocol, maximum estimators, conventional regressors, matched connectivity controls, residual grain head, threshold comparisons, mechanical predictions, and uncertainty calculations. Code is licensed under BSD-3-Clause; the separately deposited simulation data use CC BY 4.0. The project code is maintained at [https://github.com/ORNL/HydraGNN/tree/paper/fip-r2-release](https://github.com/ORNL/HydraGNN/tree/paper/fip-r2-release); this archive preserves the software snapshot used for these analyses.

## Fixed-duration joint models used for the main results

Extract the code into a new empty working directory, separate from the downloaded
deposit metadata. The code's root CITATION.cff cites upstream HydraGNN; the
dataset CITATION.bib provides its BibTeX entry. Keep both in their own locations.
Extract FIP_fixed_joint_models.zip into this source root, in addition to
FIP_steel_graphs.zip and FIP_models_and_partitions.zip. The main graph uses G,
120 fixed epochs and the minimum combined stopping loss (best_joint). GM and
the five other architectures are matched comparisons. All use the same
fold-specific preprocessing in the older model archive. The older adaptive
maximum-error-selected graphs are separate supplementary comparisons.

For the default assembled layout, run these commands from the extracted source root:

```bash
python examples/fip_r2/replay_fixed_joint.py --repeat 0 --fold 0 --arm G --limit 2 --out check_G
python examples/fip_r2/replay_fixed_joint.py --repeat 0 --fold 0 --arm GM --limit 2 --out check_GM
python examples/fip_r2/replay_fixed_joint.py --repeat 0 --fold 0 --arm G --residual critical_treatment --limit 2 --out check_residual
```

Omit `--limit` to replay the entire fold. These commands perform inference only;
they never change the deposited weights. Replay compares continuous predictions
with the saved reference and reports any tail-membership differences caused by
CPU/GPU arithmetic at a threshold boundary. Published statistics use the recorded
canonical endpoint arrays. Residual replay follows the recorded convention:
CPU encoder features and the corresponding canonical G grain predictions.

To fit a new fixed-duration model in a new output directory:
`python examples/fip_r2/train_fixed_joint.py --repeat 0 --fold 0 --arm G --device cuda --out new_G`.
The training kernels, initialization, minibatch permutations, constant learning
rate and joint stopping loss match the recorded experiment. The deposited model
and recipe are the reference for the reported results. Numerical libraries and
hardware can affect reruns.
This compact training entrypoint writes best_joint.pt only. The deposited
original trajectories also contain best_maximum.pt and final.pt for the
separate checkpoint-selection comparisons.

Detailed numerical results are in FIP_analysis_results.zip, including material
provided in the data deposit instead of the compact journal supplement. The
record documentation and archive data dictionaries identify each study separately.
The distributed analysis scripts are selected numerical kernels and entrypoints;
they are not a tested end-to-end rerun of every manuscript analysis. Complete
recorded numerical results are supplied separately from these scripts.
The commands in the following historical sections describe the adaptive
maximum-error-selected or original split assessments, not the main G model.

## Source and environment

The project source is the [paper/fip-r2-release branch](https://github.com/ORNL/HydraGNN/tree/paper/fip-r2-release) of HydraGNN. The two HydraGNN changes enable configured SAGE dropout and its configuration argument.

`HydraGNN_fip_core.patch` records these two changes as a zero-context patch (`git apply --unidiff-zero`); the branch helper installs their complete source files directly.

The observed environment used Python 3.11.6, NumPy 1.26.4, SciPy 1.14.1, scikit-learn 1.5.1, PyTorch 2.8.0 and PyTorch Geometric 2.6.1, with CUDA 12.8. `requirements-observed.txt` records installed package versions; it is an environment record rather than a hardware-independent installer. Install HydraGNN from this checkout with `python -m pip install -e .`. The optional threshold likelihood library requires a C++17 compiler (`g++`) and is built from `core_native.cpp` on first use.

## Code and data locations

For exact reproduction, use the complete `FIP_code.zip` supplied with dataset
DOI [10.5281/zenodo.24629566](https://doi.org/10.5281/zenodo.24629566).
It contains the source and required module layout, so replay does not fetch code
from GitHub. The GitHub branch is a development location; its contents and folder
names may change. Later GitHub versions are not assumed to reproduce these weights.

The simplest layout extracts code and data archives into one empty directory.
You can rename or move that whole directory. Alternatively, fixed-model replay
and training accept a separate data directory:

```bash
export FIP_DATA_ROOT="/path/to/extracted data"
export FIP_DATA_MANIFEST="/path/to/downloaded/FILE_MANIFEST.json"
python "/path/to/extracted code/examples/fip_r2/replay_fixed_joint.py" \
  --repeat 0 --fold 0 --arm G --limit 2 --out "/path/to/new output"
```

In PowerShell, set the same variables with `$env:FIP_DATA_ROOT = 'D:/data'`
and `$env:FIP_DATA_MANIFEST = 'D:/downloads/FILE_MANIFEST.json'`.
The code root is determined from the installed snapshot, not the current working
directory. `FIP_DATA_ROOT` defaults to that root; the legacy `FIP_RELEASE_ROOT`
variable supplies a fallback when `FIP_DATA_ROOT` is unset.

If extracted data folders or filenames are reorganized, set `FIP_DATA_LAYOUT` to
a JSON file mapping archive-relative names to locations inside `FIP_DATA_ROOT`.
For example:

```json
{
  "examples/cpfem_fip_data/outputs/full_data_v5.pt": "inputs/steel.pt",
  "final_models": "models",
  "revision_restart_2026_10_05/new_studies/final_repeated_evaluation": "partitions"
}
```

Keys can identify a file or a directory prefix; the longest matching prefix
wins. Values must remain relative to the data root. Without a mapping, archive
paths are used unchanged. Keep the published `FILE_MANIFEST.json` unchanged: its
logical names and checksums identify resources independently of their locations.
Only load trusted, checksum-verified pickle and PyTorch files from this release.

These configurable data locations cover `replay_fixed_joint.py`,
`train_fixed_joint.py`, and `replay_residual.py --check-only`. The historical full
analysis and residual-feature reconstruction scripts expect code and data
assembled with the archived internal layout. Run those scripts from a separate
writable assembled copy; some write results beside their source. Their code and
data may be moved together, but arbitrary internal reorganization is unsupported.
Use the archived source snapshot for these analyses rather than transplanting
individual scripts into a different GitHub layout.

The manifests distinguish the original 47-SVE assessment, repeated 940-SVE
assessment, and aluminum diagnostic. Do not combine results solely by model name.
New residual training receives a new source-version identifier; it does not
replace the identity of a deposited checkpoint.

## Checks and execution

```bash
python examples/fip_r2/check_release.py --imports
python examples/fip_r2/run.py replay --show
python examples/fip_r2/run.py replay -- --help
python examples/fip_r2/run.py uncertainty -- --help
```

`run.py` lists the supported study entrypoints. Use `--show` to inspect an entrypoint without executing it. Scripts that do not expose an argument parser are run without extra arguments and use the declared fixed settings. Their outputs can replace corresponding results in a writable working copy.

The separate adaptive repeated-evaluation model is in `examples/fip_revision_restart_20261005/final_repeated_evaluation/gnn/runner.py`. Its factory installs the grain residual decoder and the shared graph-context projector before loading weights or building the optimizer. It has 377,974 parameters. The saved checkpoint and fitted preprocessing must come from the same repeat/fold.

For the separate adaptive-model comparison, run replay, bridge, size baselines, calibration and bridge comparison. The fitted offset/slope uses only eligible stopping SVEs, and insufficient selected tails use the fitting-set mean maximum at the same physical size. The minimum of six finite input grain peaks is distinct from the minimum of four selected peaks.

To load a published residual head independently of the version assigned to relocated source:

```bash
python examples/fip_r2/replay_residual.py --repeat 0 --fold 0 \
  --arm critical_treatment --source-version 55f907da468ecf20 \
  --checkpoint-sha256 SHA256_FROM_DATA_MANIFEST --out residual_check --check-only
```

In an assembled code-and-data copy, omit `--check-only` to reconstruct the frozen graph features and export residual grain predictions for that fold. This route verifies the published head-selection seal, strictly loads both networks and performs no optimization. Its output folder must be new.

To train the fixed residual experiment in a new working copy, run `python examples/fip_r2/run.py residual-head -- --pair all --prepare`. After all ten preparations complete, this creates `training_config_<version>.json` in the residual study directory. Pass that file to `python examples/fip_r2/run.py residual-head -- --pair all --fit --device cuda:0 --release PATH_TO_TRAINING_CONFIG`. The configuration fixes both arms, all twenty fits, partitions, preparations and source hashes. An explicit `--fit` command starts fitting after this configuration is verified. The comparison code accepts `FIP_RESIDUAL_VERSION` when analyzing a new version.

The large intermediate residual feature caches are not distributed; replay regenerates them from the supplied graph data and saved weights. Compact results and unique legacy maximum-route arrays are in FIP_analysis_results.zip.

The original 47-SVE training and plotting code is under `examples/fip_unified/isaac_v10_t011_multiseed/code/`. The aluminum block-maximum calculations are under `revision_final/working/aluminum_160_audit_2026_11_02/block_maxima/`; these are observed-response diagnostics, not steel predictive validation.

## File provenance

FIP_CODE_MANIFEST.json identifies the scientific source overlay. The Zenodo
FILE_MANIFEST.json gives checksums for each archive member, including code,
scientific inputs and reported outputs.

Dataset DOI: 10.5281/zenodo.24629566. See the Zenodo record for citation metadata.

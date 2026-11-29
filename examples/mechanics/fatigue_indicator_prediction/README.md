# Grain fatigue and SVE maximum prediction

Dataset: [10.5281/zenodo.24629566](https://doi.org/10.5281/zenodo.24629566).

This is the submitted fixed-duration joint model from paper/fip-r2-release (342b80e9), using current HydraGNN's factory and explicit SAGE convolution dropout.

Extract existing FIP_steel_graphs.zip, FIP_models_and_partitions.zip and FIP_fixed_joint_models.zip into one external directory. Preserve archive identities/checksums. The cohort contains 940 steel SVEs. Archived preprocessing pickles retain dataset.FIPDataset identity; load only trusted, verified files.

For the closest historical reproduction, replay and train with the archived
preprocessing:

    python examples/mechanics/fatigue_indicator_prediction/run.py replay --data-root /data/fip --repeat 0 --fold 0 --out /work/fip_replay
    python examples/mechanics/fatigue_indicator_prediction/run.py train --data-root /data/fip --repeat 0 --fold 0 --device cuda --out /work/fip_fit
    python examples/mechanics/fatigue_indicator_prediction/run.py evaluate --data-root /data/fip --repeat 0 --fold 0 --checkpoint /work/fip_fit/best_joint.pt --out /work/fip_eval

Repeat for repeats 0 and 1 and folds 0-4. G is principal; --arm GM supplies mean
pooling. To refit preprocessing using the installed library versions, first run:

    python examples/mechanics/fatigue_indicator_prediction/run.py prepare --data-root /data/fip --repeat 0 --fold 0 --out /work/fip_prepared

Then pass --prepared-root /work/fip_prepared to both train and evaluate, using
new output directories. Preparation fits transformations on fitting identities
only. Omitting --prepared-root uses archived preprocessing and epoch permutations.

The model has 377,974 parameters, three width-256 SAGE layers, residual grain output and size conditioning. The joint objective combines Gaussian likelihood, Huber auxiliary terms and the specified grain-tail penalty. Training uses 120 constant-learning-rate AdamW epochs (0.0001586668862464421), batch 16, weight decay 1e-5, and minimum joint stopping-loss selection.

Replay loads strictly. For the default published checkpoint, it compares grain
peaks/direct maxima with reference arrays at 1e-4 fitting-standard-deviation
tolerance. Custom checkpoints receive identity and configuration checks.
Full replay and evaluation reconstruct
physical outputs and calibrate the extreme-value bridge on stopping data only.
Both write predictions.npz, calibration.json and metrics.json for aggregation.
Replay with --limit runs inference on the requested subset without bridge
calibration, including the parity check for the default published checkpoint.
Its output cannot be aggregated, even when the limit covers the whole fold.
Tiny numerical changes can alter discrete tail membership near thresholds.
Initialization digests are recorded separately from saved-weight parity.

This example covers the principal joint models; the historical release retains broader ablation, residual-treatment and uncertainty studies.

## Archived versus refitted preprocessing

Use the archived preprocessing (omit --prepared-root) for reference checkpoint
parity and the closest historical training reproduction. The prepare command
is a fresh fit with the installed scikit-learn/SciPy versions. It preserves
fitting identities, but fitted power-transform coefficients and inverse
clipping bounds may change slightly across versions. Such a refit is a
separately recorded modern preparation, not a promise of bitwise estimator
state. The strict published-replay threshold is retained and can reject
combining refitted transforms with historical weights; do not loosen it to
hide a preprocessing mismatch. A new fit should be evaluated using the same
prepared state it trained with.

Custom checkpoints record repeat, fold, arm, configuration and hashes of the
graphs, partition and preprocessing inputs. Evaluation rejects mismatches.
The default published checkpoint is verified against its selection-record
checksum before numerical replay.


The [tested environment guide](../ENVIRONMENT.md) also records the original
FIP software profile. A raw-data refit on repeat 0 / fold 0 with that profile
reproduced the archived transformation state exactly using the current source.
## Paper result aggregation and citation

For the submitted comparison, pool the five held-out folds into all 940 SVEs
within each repeat, calculate physical-scale R2 for that repeat, then average
the two repeat scores. An unweighted mean of ten fold R2 values is a different
quantity. Name outputs repeat0_fold0 through repeat1_fold4 (or prefix each
with fip_) under one runs directory, then run:

    python examples/mechanics/fatigue_indicator_prediction/aggregate.py --runs-root /work/fip_runs --partitions /data/fip/revision_restart_2026_10_05/new_studies/final_repeated_evaluation/partitions.json --out /work/fip_comparison.json

Keep each run's recipe.json or replay.json beside predictions.npz; the helper
rejects missing or mismatched repeat/fold/arm provenance, limited replays and
replays that failed published-checkpoint parity. Released archive
inputs use the explicit arm directory. The helper checks held-out identities against the released partitions and
requires identical aligned physical targets across the two repeats. It
reports per-repeat metrics, their mean, and a descriptive sample standard
deviation across two repeats. Report direct maxima without calibration and the bridge with its
recorded stopping-set calibration separately.

- Erdem Caliskan, Anik Das Anto, Stephanie TerMaath, Reza Abedi, and Massimiliano Lupo Pasini. “Extreme-value-aware graph surrogates for fatigue localization in austenitic stainless steel.” Manuscript under review at the *International Journal of Plasticity* (2026).

See [all references](../REFERENCES.md) and [BibTeX](../references.bib), including the related dissertation.

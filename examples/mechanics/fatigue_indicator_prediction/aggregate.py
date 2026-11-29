"""Pool evaluation predictions within each FIP repeat, as in the paper."""

import argparse
import json
from pathlib import Path

import numpy as np

CASES = ("lcf_fs", "lcf_wp", "hcf_fs", "hcf_wp")
ROUTES = ("direct_prediction", "calibrated_bridge")
FOLDS = [(repeat, fold) for repeat in range(2) for fold in range(5)]
FIELDS = ("dataset_idx", "y_true", *ROUTES)


def prediction_path(root, repeat, fold, arm):
    name = f"repeat{repeat}_fold{fold}"
    options = (
        root / name / "predictions.npz",
        root / f"fip_{name}" / "predictions.npz",
        root / name / arm / "endpoints" / "evaluation.npz",
    )
    found = [path for path in options if path.is_file()]
    if len(found) != 1:
        raise ValueError(
            f"Expected one prediction file for {name} under {root}; found {found}."
        )
    path = found[0]
    if path.name == "predictions.npz":
        sidecars = [
            path.with_name(name)
            for name in ("recipe.json", "replay.json")
            if path.with_name(name).is_file()
        ]
        if not sidecars:
            raise ValueError(f"Missing run provenance next to {path}.")
        for metadata in sidecars:
            recorded = json.loads(metadata.read_text())
            if recorded.get("full_evaluation") is False:
                raise ValueError(f"Limited replay cannot be aggregated: {metadata}.")
            if recorded.get("published_parity_passed") is False:
                raise ValueError(f"Published checkpoint parity failed: {metadata}.")
            for key, expectation in (("repeat", repeat), ("fold", fold), ("arm", arm)):
                if recorded.get(key) != expectation:
                    raise ValueError(f"Missing or unexpected {key} in {metadata}.")
    return path


def read_fold(path, expected_ids):
    with np.load(path, allow_pickle=False) as archive:
        missing = sorted(set(("cases", *FIELDS)) - set(archive.files))
        if missing:
            raise ValueError(
                f"Missing prediction fields {missing} in {path}. "
                "Rerun full replay or evaluate without --limit."
            )
        if tuple(archive["cases"].tolist()) != CASES:
            raise ValueError(f"Unexpected fatigue case order in {path}.")
        arrays = {name: archive[name].copy() for name in FIELDS}
    ids = arrays["dataset_idx"]
    expected = np.asarray(expected_ids)
    if (
        ids.ndim != 1
        or not len(ids)
        or ids.dtype.kind not in "iu"
        or len(np.unique(ids)) != len(ids)
        or not np.array_equal(np.sort(ids), np.sort(expected))
    ):
        raise ValueError(
            f"Prediction identities do not match the evaluation partition in {path}."
        )
    for name in FIELDS[1:]:
        values = arrays[name]
        if values.shape != (len(ids), len(CASES)) or not np.isfinite(values).all():
            raise ValueError(
                f"Expected finite {len(ids)} by {len(CASES)} {name} in {path}."
            )
        arrays[name] = values.astype(np.float64, copy=False)
    return arrays


def aggregate(root, partitions, arm="G"):
    expected = {(p["repeat"], p["fold"]): p["evaluation"] for p in partitions}
    if len(partitions) != len(FOLDS) or set(expected) != set(FOLDS):
        raise ValueError("Expected exactly two repeats of five evaluation partitions.")
    scores = {route: {"r2": [], "mae": [], "rmse": []} for route in ROUTES}
    fold_counts = []
    reference = None
    for repeat in range(2):
        folds, counts = [], []
        for fold in range(5):
            path = prediction_path(root, repeat, fold, arm)
            fields = read_fold(path, expected[repeat, fold])
            folds.append(fields)
            counts.append(len(fields["dataset_idx"]))
        fold_counts.append(counts)
        pooled = {
            key: np.concatenate([fields[key] for fields in folds]) for key in FIELDS
        }
        order = np.argsort(pooled["dataset_idx"])
        ids, target = (pooled[key][order] for key in ("dataset_idx", "y_true"))
        if len(np.unique(ids)) != len(ids):
            raise ValueError(
                f"Repeat {repeat} predicts an SVE in more than one held-out fold."
            )
        if reference is None:
            reference = ids, target
        elif not np.array_equal(ids, reference[0]) or not np.array_equal(
            target, reference[1]
        ):
            raise ValueError(
                "The two repeats must contain identical SVE identities and aligned truth."
            )
        variance = np.sum((target - target.mean(axis=0)) ** 2, axis=0)
        if (variance <= 0).any():
            raise ValueError(
                f"Repeat {repeat} has a constant target; pooled R² is undefined."
            )
        for route in ROUTES:
            residual = pooled[route][order] - target
            squared = residual**2
            values = scores[route]
            values["r2"].append(1 - squared.sum(axis=0) / variance)
            values["mae"].append(np.abs(residual).mean(axis=0))
            values["rmse"].append(np.sqrt(squared.mean(axis=0)))

    return {
        "arm": arm,
        "cases": list(CASES),
        "n_physical_sves": len(reference[0]),
        "held_out_predictions": sum(map(sum, fold_counts)),
        "held_out_fold_counts_by_repeat": fold_counts,
        "aggregation": "Pool all five folds within a repeat, score each repeat, then average the two scores.",
        "sample_sd_note": "Sample SD across the two repeat scores, descriptive of partition variation on the same SVEs.",
        "routes": {
            route: {
                metric: {
                    "scores_by_repeat": np.asarray(values).tolist(),
                    "mean": np.mean(values, axis=0).tolist(),
                    "sample_sd": np.std(values, axis=0, ddof=1).tolist(),
                }
                for metric, values in by_metric.items()
            }
            for route, by_metric in scores.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument(
        "--partitions", type=Path, required=True, help="Released partitions.json."
    )
    parser.add_argument(
        "--arm",
        choices=("G", "GM"),
        default="G",
        help="Required model arm; checked against run provenance or archive layout.",
    )
    parser.add_argument("--out", type=Path, help="JSON destination; default is stdout.")
    args = parser.parse_args()
    try:
        result = aggregate(
            args.runs_root, json.loads(args.partitions.read_text()), args.arm
        )
        payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    if args.out is None:
        print(payload, end="")
    else:
        args.out.write_text(payload)


if __name__ == "__main__":
    main()

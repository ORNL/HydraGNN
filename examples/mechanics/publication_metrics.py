"""Opt-in historical table/figure diagnostics, separate from full-set metrics."""

from collections import defaultdict
import re

import numpy as np


def validate_protocol(prepared, subset):
    example = prepared["example"]
    normalization = prepared["normalization"]
    expected_counts = {
        "crystal_plasticity_multitask": (6885, 381, 384),
        "micro2d": (53859, 2992, 2993),
        "voronoi_damage": (360, 20, 20),
    }
    if (
        example in expected_counts
        and tuple(len(prepared["splits"][name]) for name in ("train", "val", "test"))
        != expected_counts[example]
    ):
        raise ValueError(
            "Publication diagnostic requires the complete historical cohort."
        )
    if example == "crystal_plasticity_multitask":
        if (
            subset != "val-test"
            or prepared.get("split_protocol", "parent-sve") != "graph-stratified"
            or normalization["mode"] != "historical"
        ):
            raise ValueError(
                "Table 3 requires graph-stratified, historical normalization and val-test."
            )
    elif example == "micro2d":
        if (
            subset != "test"
            or not normalization.get("physical_reference_supplied")
            or normalization.get("contrast_encoding") != "published"
        ):
            raise ValueError(
                "Table 2 requires published contrast encoding, physical references and test."
            )
    elif example == "voronoi_damage":
        if subset != "test":
            raise ValueError("Figure 14 diagnostic requires the test split.")
    else:
        raise ValueError("No separate publication diagnostic for this example.")


def component_r2(truth, prediction):
    total = np.sum((truth - truth.mean(axis=0)) ** 2, axis=0)
    error = np.sum((prediction - truth) ** 2, axis=0)
    return 1 - safe_ratio(error, total)


def safe_ratio(numerator, denominator):
    numerator, denominator = np.broadcast_arrays(numerator, denominator)
    output = np.full(numerator.shape, np.nan, dtype=np.float64)
    np.divide(numerator, denominator, out=output, where=denominator != 0)
    return output


def json_finite(value):
    """Represent undefined diagnostic ratios as JSON null."""
    if isinstance(value, dict):
        return {key: json_finite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_finite(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def table3_worst_five(y_true, y_pred, source_ids):
    """Use physical-unit val+test predictions, in head order starting with x/y curves."""
    target = np.asarray(y_true, dtype=np.float64)[:, :48]
    pred = np.asarray(y_pred, dtype=np.float64)[:, :48]
    if target.shape != pred.shape or target.shape[1] != 48 or len(target) < 5:
        raise ValueError("Table 3 requires at least five aligned physical x/y curves.")
    if (
        len(source_ids) != len(target)
        or not np.isfinite(target).all()
        or not np.isfinite(pred).all()
    ):
        raise ValueError("Expected finite predictions and aligned identities.")
    # Pool both curves (48 points) for ranking, then pool only one direction for scores.
    combined_rmse = np.sqrt(np.mean((target - pred) ** 2, axis=1))
    worst = np.argsort(combined_rmse, kind="stable")[-5:][::-1]
    report = {
        "source_ids_largest_error_first": [str(source_ids[i]) for i in worst],
        "combined_two_curve_rmse": combined_rmse[worst].tolist(),
        "candidate_graphs": len(target),
        "selected_graphs": 5,
        "direction": {},
    }
    for direction, start in (("x", 0), ("y", 24)):
        y = target[worst, start : start + 24].ravel()
        p = pred[worst, start : start + 24].ravel()
        err = p - y
        mse = np.mean(err**2)
        report["direction"][direction] = {
            "r2": float(component_r2(y, p)),
            "mae_mpa": float(np.mean(np.abs(err))),
            "rmse_mpa": float(np.sqrt(mse)),
            "nrmse_peak_percent": float(safe_ratio(100 * np.sqrt(mse), np.max(y))),
            "l_infinity_mpa": float(np.max(np.abs(err))),
        }
    return report


def micro_table2(y_true, y_pred, source_ids):
    """Average four component metrics over the complete test geometries."""
    parsed = []
    groups = defaultdict(list)
    for index, source_id in enumerate(source_ids):
        match = re.fullmatch(r"(\d+)/log10_ratio=(-?\d+)", str(source_id))
        if match is None:
            raise ValueError("Unrecognized Micro2D physical source identity.")
        row, log_ratio = map(int, match.groups())
        parsed.append((row, log_ratio))
        groups[row].append(index)
    expected = {-3, -2, -1, 1, 2, 3}
    retained = []
    for indices in groups.values():
        ratios = [parsed[i][1] for i in indices]
        if len(set(ratios)) != len(ratios) or not set(ratios) <= expected:
            raise ValueError("Repeated or invalid Micro2D contrast.")
        if set(ratios) == expected:
            retained.extend(indices)
    if not retained:
        raise ValueError("No complete six-contrast test geometries.")
    result = {
        "candidate_graphs": len(source_ids),
        "retained_graphs": len(retained),
        "complete_geometries": len(retained) // 6,
        "excluded_source_ids": [
            str(source_ids[i])
            for i in sorted(set(range(len(source_ids))) - set(retained))
        ],
        "aggregation": "mean of four component metrics; max ARE taken per component first",
        "by_modulus_ratio": {},
    }
    for log_ratio in sorted(expected):
        selected = [i for i in retained if parsed[i][1] == log_ratio]
        y, p = y_true[selected], y_pred[selected]
        absolute = abs(p - y)
        relative = safe_ratio(absolute, abs(y)) * 100
        result["by_modulus_ratio"][f"{10.0**log_ratio:g}"] = {
            "n_geometries": len(selected),
            "mae": float(absolute.mean()),
            "mean_absolute_relative_error_percent": float(relative.mean()),
            "mean_component_max_absolute_relative_error_percent": float(
                relative.max(axis=0).mean()
            ),
            "mean_component_r2": float(component_r2(y, p).mean()),
            "mean_component_prediction_cov": float(
                safe_ratio(p.std(axis=0), p.mean(axis=0)).mean()
            ),
        }
    return result


def voronoi_figure14(result, normalization):
    """Reproduce the two historical plotting errors without changing predictions."""
    y, p = result["y_true"], result["y_pred"]
    scale = np.asarray(normalization["y_range"])[3:]
    offset = np.asarray(normalization["y_min"])[3:]
    broadcast = result["normalized_prediction"][:, 3:4] * scale + offset
    return {
        "warning": (
            "Historical figure only: C11 was broadcast across all stiffness targets, "
            "and the pooled strength R2 arguments were reversed. "
            "Use metrics.json for correctly paired heads and reference-first R2."
        ),
        "stiffness_head_order": ["C11", "C12", "C22", "C33"],
        "historical_broadcast_c11_r2": component_r2(y[:, 3:], broadcast).tolist(),
        "correct_distinct_head_r2": component_r2(y[:, 3:], p[:, 3:]).tolist(),
        "historical_reversed_pooled_strength_r2": float(
            component_r2(p[:, :2].ravel(), y[:, :2].ravel())
        ),
        "correct_pooled_strength_r2": float(
            component_r2(y[:, :2].ravel(), p[:, :2].ravel())
        ),
    }


def _publication_report(prepared, result, subset):
    validate_protocol(prepared, subset)
    example = prepared["example"]
    if example == "micro2d":
        return {
            "micro2d_table2": micro_table2(
                result["y_true"], result["y_pred"], result["source_ids"]
            )
        }
    if example == "voronoi_damage":
        return {
            "voronoi_figure14_historical_plotting": voronoi_figure14(
                result, prepared["normalization"]
            )
        }
    return {
        "warning": (
            "Posthoc worst-five diagnostic over validation plus test curves; "
            "this is not an unbiased full-test score or a model-selection criterion."
        ),
        "cp2d_table3_worst_five": table3_worst_five(
            result["y_true"], result["y_pred"], result["source_ids"]
        ),
    }


def publication_report(prepared, result, subset):
    report = _publication_report(prepared, result, subset)
    if prepared["example"] == "micro2d":
        table = report["micro2d_table2"]
        if table["complete_geometries"] != 498 or table["retained_graphs"] != 2988:
            raise ValueError(
                "Table 2 requires 498 complete six-contrast test geometries."
            )
    return json_finite(report)

"""Physical outputs and stopping-only scalar calibration for fixed joint models."""

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import fixed_joint as s

STAT_NAMES = (
    "count",
    "sum_truth",
    "sum_truth_squared",
    "sum_prediction",
    "sum_prediction_squared",
    "sum_truth_prediction",
    "squared_error",
    "absolute_error",
    "signed_error",
)
PEAK_METRICS = (
    "top4_overlap_fraction",
    "true_top4_mse",
    "winner_hit_fraction",
    "maximum_squared_error",
)
FIELDS = (
    "yield_stress",
    "hardening_modulus",
    "Wp_lcf",
    "Wp_hcf",
    "sigma_amp_lcf",
    "sigma_amp_hcf",
)


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def tail_summaries(peak, offsets):
    n = len(offsets) - 1
    feature, largest = np.full((n, 4, 3), np.nan), np.full((n, 4), np.nan)
    selected = np.zeros((n, 4), np.int64)
    for i in range(n):
        grain = peak[offsets[i] : offsets[i + 1]]
        assert np.isfinite(grain).all()
        for c in range(4):
            x = grain[:, c]
            largest[i, c] = x.max()
            if len(x) < 2:
                continue
            quantile = np.clip(1 - np.mean(x > x.mean() + x.std(ddof=1)), 0, 0.99)
            tail = x[x > np.quantile(x, quantile)]
            selected[i, c] = len(tail)
            # All grain predictions are finite, so effective count is selected count.
            if len(tail) < 4:
                continue
            sd = tail.std(ddof=1)
            if sd > 0:
                feature[i, c] = [tail.mean(), sd, sd * np.log(len(tail))]
    return feature, largest, selected


def top_membership(x, count):
    count = min(count, len(x))
    cutoff = np.partition(x, len(x) - count)[len(x) - count]
    higher, tied = x > cutoff, x == cutoff
    result = higher.astype(np.float64)
    result[tied] = (count - higher.sum()) / tied.sum()
    assert np.isclose(result.sum(), count)
    return result


def peak_metrics(truth, pred):
    result = np.empty((4, len(PEAK_METRICS)))
    for c in range(4):
        y, p = truth[:, c], pred[:, c]
        true_four, pred_four = top_membership(y, 4), top_membership(p, 4)
        n = min(4, len(y))
        winner = (p == p.max()).astype(float)
        winner /= winner.sum()
        result[c] = [
            float(true_four @ pred_four / n),
            float(true_four @ ((p - y) ** 2) / n),
            float(winner @ (y == y.max())),
            float((p.max() - y.max()) ** 2),
        ]
    return result


def sufficient(truth, pred):
    result = np.empty((truth.shape[1], len(STAT_NAMES)))
    for c in range(truth.shape[1]):
        mask = np.isfinite(truth[:, c])
        y, p = truth[mask, c], pred[mask, c]
        assert np.isfinite(p).all()
        e = p - y
        result[c] = [
            len(y),
            y.sum(),
            y @ y,
            p.sum(),
            p @ p,
            y @ p,
            e @ e,
            np.abs(e).sum(),
            e.sum(),
        ]
    return result


def infer(model, inp, subset):
    ids = np.asarray(inp["part"][subset], dtype=np.int64)
    ds, stat = inp["ds"], inp["stat"]
    graphs = [ds._transform(ds._raw[int(i)]) for i in ids]
    maximum = np.asarray(
        [
            [
                ds._pergraph_target_raw_by_source(
                    ds._raw[int(i)], case + "_pergraph_max"
                )
                for case in s.CASES
            ]
            for i in ids
        ],
        dtype=np.float64,
    )
    buckets = np.asarray([int(g.size_bucket[0]) for g in graphs], dtype=np.int64)
    counts = np.asarray([g.num_nodes for g in graphs], dtype=np.int64)
    offsets = np.r_[0, np.cumsum(counts)]
    values = s.joint.build_graphs(
        graphs, maximum, buckets, stat["mean_by_size"], stat["sd_by_size"], False
    )
    node_names = np.asarray(
        ["lcf_fs_peak"] + [spec["name"] for spec in ds.per_grain_aux_targets]
    )
    graph_names = np.asarray(
        ["lcf_fs_max"] + [spec["name"] for spec in ds.aux_pergraph_targets]
    )
    assert tuple(graph_names[8:14]) == FIELDS
    graph_truth = np.column_stack(
        [maximum[:, 0]]
        + [
            np.asarray(
                [
                    ds._pergraph_target_raw_by_source(ds._raw[int(i)], spec["source"])
                    for i in ids
                ]
            )
            for spec in ds.aux_pergraph_targets
        ]
    )
    assert np.array_equal(graph_truth[:, :4], maximum)
    device = next(model.parameters()).device
    (
        graph_raw,
        graph_output,
        graph_target,
        pred_peaks,
        true_peaks,
        node_stats,
        peak_quality,
        seen,
    ) = ([], [], [], [], [], [], [], [])
    model.eval()
    with torch.no_grad():
        for batch in s.loader(values):
            positions = batch.study_position.tolist()
            batch = batch.to(device)
            pn, pg = model(batch)
            pn64, pg64 = pn.double().cpu().numpy(), pg.double().cpu().numpy()
            direct = (
                s.joint.inverse_graph(
                    pg,
                    batch.size_bucket.flatten().long(),
                    False,
                    stat["mean_by_size"],
                    stat["sd_by_size"],
                    inp["components"],
                )
                .cpu()
                .numpy()
            )
            nb = batch.size_bucket.flatten().long()[batch.batch].cpu().numpy()
            raw_node = np.column_stack(
                [ds.inverse_pergrain_target(pn64[:, 0], bucket_ids=nb)]
                + [
                    ds.inverse_per_grain_aux_target(c - 1, pn64[:, c], bucket_ids=nb)
                    for c in range(1, 16)
                ]
            )
            raw_graph = np.column_stack(
                [ds.inverse_pergraph_target(pg64[:, 0])]
                + [
                    ds.inverse_aux_pergraph_target(
                        c - 1, pg64[:, c], bucket_ids=buckets[positions]
                    )
                    for c in range(1, 14)
                ]
            )
            np.testing.assert_allclose(raw_graph[:, :4], direct, rtol=1e-5, atol=1e-8)
            raw_graph[:, :4] = direct
            assert np.isfinite(raw_node).all() and np.isfinite(raw_graph).all()
            batch_offsets = batch.ptr.cpu().numpy()
            for j, position in enumerate(positions):
                source = ds._raw[int(ids[position])]
                truth = np.column_stack(
                    [
                        getattr(source, ds.per_grain_target_field)[
                            :, ds.per_grain_target_col
                        ].numpy()
                    ]
                    + [
                        getattr(source, spec.get("field", "fs_fip"))[
                            :, int(spec["col"])
                        ].numpy()
                        for spec in ds.per_grain_aux_targets
                    ]
                ).astype(np.float64)
                truth[:, 1:][source.per_grain_aux_nan_mask.numpy()] = np.nan
                truth[:, :4] = np.column_stack(
                    [
                        getattr(source, case + "_fip_dist")[:, 0].numpy()
                        for case in s.CASES
                    ]
                )
                pred = raw_node[batch_offsets[j] : batch_offsets[j + 1]]
                assert np.array_equal(truth[:, :4].max(0), maximum[position])
                node_stats.append(sufficient(truth, pred))
                peak_quality.append(peak_metrics(truth[:, :4], pred[:, :4]))
                pred_peaks.append(pred[:, :4])
                true_peaks.append(truth[:, :4])
            graph_raw.append(raw_graph)
            graph_output.append(pg.cpu().numpy())
            graph_target.append(batch.pg_target.cpu().numpy())
            seen.extend(ids[positions])
    assert np.array_equal(seen, ids)
    peak, true_peak = np.concatenate(pred_peaks), np.concatenate(true_peaks)
    tail, largest, count = tail_summaries(peak, offsets)
    raw_bridge = tail[:, :, 0] + np.sqrt(6) / np.pi * tail[:, :, 2]
    eligible = np.isfinite(raw_bridge)
    uncalibrated = stat["mean_by_size"][buckets].copy()
    uncalibrated[eligible] = raw_bridge[eligible]
    return dict(
        cases=np.asarray(s.CASES),
        dataset_idx=ids,
        size_bucket=buckets,
        size_um=s.SIZES[buckets],
        grain_count=counts,
        offsets=offsets,
        y_true=maximum,
        direct_prediction=np.concatenate(graph_raw)[:, :4],
        graph_mean_raw=np.concatenate(graph_raw),
        graph_target_raw=graph_truth,
        graph_mean_names=graph_names,
        graph_transformed=np.concatenate(graph_output),
        graph_target_transformed=np.concatenate(graph_target),
        node_names=node_names,
        node_sufficient_statistics=np.asarray(node_stats),
        node_statistic_names=np.asarray(STAT_NAMES),
        pred_peak=peak,
        true_peak=true_peak,
        peak_metrics=np.asarray(peak_quality),
        peak_metric_names=np.asarray(PEAK_METRICS),
        tail_moments=tail,
        selected_count=count,
        raw_eligible_bridge=raw_bridge,
        bridge_eligible=eligible,
        uncalibrated_bridge=uncalibrated,
        maximum_predicted_grain=largest,
        fitting_maximum_mean=stat["mean_by_size"],
        fitting_maximum_sd=stat["sd_by_size"],
        fitting_maximum_variance=stat["checkpoint_variance_by_size"],
        fitting_grain_sd=stat["grain_case_sd"],
    )


def calibrators(stop):
    result, objects = [], []
    for c, case in enumerate(s.CASES):
        valid = stop["bridge_eligible"][:, c]
        assert valid.sum() >= 10
        x = stop["raw_eligible_bridge"][valid, c, None]
        scaler = StandardScaler().fit(x)
        ridge = Ridge(alpha=10).fit(scaler.transform(x), stop["y_true"][valid, c])
        result.append(
            dict(
                case=case,
                calibration_ids=stop["dataset_idx"][valid].tolist(),
                alpha=10,
                center=float(scaler.mean_[0]),
                scale=float(scaler.scale_[0]),
                coefficient=float(ridge.coef_[0]),
                intercept=float(ridge.intercept_),
            )
        )
        objects.append((scaler, ridge))
    return result, objects


def apply_calibration(data, objects):
    out = data["fitting_maximum_mean"][data["size_bucket"]].copy()
    for c, (scaler, ridge) in enumerate(objects):
        valid = data["bridge_eligible"][:, c]
        if valid.any():
            out[valid, c] = ridge.predict(
                scaler.transform(data["raw_eligible_bridge"][valid, c, None])
            )
    assert np.isfinite(out).all()
    return out

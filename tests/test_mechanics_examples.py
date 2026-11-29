"""Small real computations for mechanics examples; no external paper data."""

import argparse
import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from examples.mechanics import runner
from examples.mechanics.crystal_plasticity_multitask import data as cp

pytestmark = pytest.mark.mpi_skip()


def tiny():
    graphs = []
    for i in range(9):
        x = torch.tensor([[float(i) / 10, 0.0], [1.0, float(i) / 10], [0.0, 1.0]])
        graphs.append(
            Data(
                x=x,
                pos=x.clone(),
                edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]),
                edge_attr=torch.ones(4, 3),
                y=torch.tensor([[float(i) / 10]]),
                dataset_name=torch.tensor([0]),
            )
        )
    return dict(
        graphs=graphs,
        splits=dict(train=[0, 1, 2, 3, 4], val=[5, 6], test=[7, 8]),
        head_names=["response"],
        head_dims=[1],
        normalization={"kind": "minmax", "y_min": [10.0], "y_range": [2.0]},
        source_ids=[str(i) for i in range(9)],
        example="phase_field_damage",
        schema_version=1,
    )


def config():
    return dict(
        model=dict(
            input_dim=2,
            hidden_dim=8,
            num_conv_layers=2,
            activation="relu",
            shared_layers=1,
            shared_dim=4,
            head_layers=[4],
            output_dims=[1],
            edge_dim=3,
        ),
        train=dict(
            epochs=2,
            batch_size=3,
            lr=0.001,
            min_lr=1e-6,
            weight_decay=0.01,
            loss="mse",
            weights=[1.0],
            seed=42,
            early_stopping=False,
            selection="final",
        ),
    )


def test_prepare_rejects_overlapping_partitions():
    p = tiny()
    p["splits"]["test"] = [6, 7, 8]
    with pytest.raises(ValueError, match="overlapping"):
        runner.validate_prepared(p)


def test_checkpoint_round_trip_and_physical_predictions(tmp_path, monkeypatch):
    p = tiny()
    cfg = config()
    runner.validate_prepared(p)
    path = tmp_path / "prepared.pt"
    torch.save({**p, "graphs": [g.to_dict() for g in p["graphs"]]}, path)
    restored = runner.load_prepared(path, "phase_field_damage")
    out = tmp_path / "run"
    out.mkdir()
    args = argparse.Namespace(
        device="cpu",
        epochs=2,
        out=out,
        prepared=path,
        example="phase_field_damage",
    )
    runner.train(args, restored, cfg)
    state = torch.load(out / "final.pt", weights_only=True)
    model, _ = runner.model_for(cfg, restored)
    model.load_state_dict(state["model_state_dict"], strict=True)
    again = tmp_path / "again"
    again.mkdir()
    runner.evaluate(model, restored, cfg, again, "cpu")
    with (
        np.load(out / "predictions.npz") as first,
        np.load(again / "predictions.npz") as second,
    ):
        np.testing.assert_array_equal(first["y_pred"], second["y_pred"])
        np.testing.assert_allclose(first["y_true"], [[11.4], [11.6]], rtol=0, atol=1e-6)
    assert state["prepared_sha256"] == runner.sha256(path)
    assert json.loads((out / "metrics.json").read_text())["n_graphs"] == 2
    combined = tmp_path / "combined"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run.py",
            "evaluate",
            "--prepared",
            str(path),
            "--checkpoint",
            str(out / "final.pt"),
            "--out",
            str(combined),
            "--subset",
            "val-test",
        ],
    )
    runner.main("phase_field_damage")
    record = json.loads((combined / "evaluation.json").read_text())
    assert record["subset"] == "val-test"
    assert "normalized_objective" in record
    assert "normalized_test_objective" not in record
    assert json.loads((combined / "metrics.json").read_text())["n_graphs"] == 4


def test_legacy_fiber_mapping_and_cp_dropout_mapping():
    state = {
        "module.graph_shared.2.weight": torch.ones(1),
        "module.heads_NN.0.4.bias": torch.ones(1),
    }
    mapped = runner.legacy_state_dict(state, "micro2d", None)
    assert set(mapped) == {
        "graph_shared.branch-0.2.weight",
        "heads_NN.0.branch-0.4.bias",
    }
    mapped = cp.legacy_state_dict(
        {
            "module.graph_shared.branch-0.3.weight": torch.ones(1),
            "module.heads_NN.2.branch-0.6.bias": torch.ones(1),
        }
    )
    assert set(mapped) == {
        "graph_shared.branch-0.2.weight",
        "heads_NN.2.branch-0.4.bias",
    }


def test_cp_quaternion_sign_and_relative_orientation():
    quat = cp._node_quat(torch.tensor([[0.0, 0.0, 0.0], [90.0, 0.0, 0.0]]))
    edges = torch.tensor([[0, 1], [1, 0]])
    features = cp._edge_features(quat, edges)
    torch.testing.assert_close(
        features[:, 0], torch.full((2,), torch.pi / 2), atol=1e-6, rtol=1e-6
    )
    torch.testing.assert_close(
        features[:, 1], torch.full((2,), 2**-0.5), atol=1e-6, rtol=1e-6
    )
    torch.testing.assert_close(features[0, 4], -features[1, 4], atol=0, rtol=0)
    torch.testing.assert_close(
        cp._edge_features(-quat, edges), features, atol=0, rtol=0
    )


def test_fip_inverse_transform_and_tail_objective():
    base = (
        Path(__file__).resolve().parents[1]
        / "examples/mechanics/fatigue_indicator_prediction"
    )

    def load(name):
        spec = importlib.util.spec_from_file_location(
            "test_fip_" + name, base / (name + ".py")
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    k = load("kernels")
    losses = load("losses")
    output = torch.tensor([[-1.0, 0.0, 1.0, 2.0]])
    component = dict(
        outer_sd=1.0,
        outer_mean=0.0,
        inner_sd=1.0,
        inner_mean=0.0,
        lam=1.0,
        clip_low=-10.0,
        clip_high=10.0,
        fallback=0.0,
    )
    actual = k.inverse_graph(
        output, torch.tensor([0]), False, None, None, [component] * 4
    )
    torch.testing.assert_close(actual, output.double(), atol=1e-12, rtol=1e-12)
    pred = torch.zeros(10, 20, requires_grad=True)
    target = torch.zeros_like(pred)
    target[:, :4] = 1
    # Four max-channel NLLs average to .5; tail MSE contributes .5.
    loss = losses.paper_loss()(pred, target)
    torch.testing.assert_close(loss, torch.tensor(1.0))
    loss.backward()
    assert torch.isfinite(pred.grad).all()


def test_native_knn_accepts_noncontiguous_coordinate_views():
    from examples.mechanics.fiber_composites.common import graph

    points = np.random.default_rng(53).random((31, 2)).astype(np.float32)
    row_major = graph(points, points, [1.0], neighbors=10, undirected=True)
    column_major = graph(
        np.asfortranarray(points), points, [1.0], neighbors=10, undirected=True
    )
    torch.testing.assert_close(
        row_major.edge_index, column_major.edge_index, rtol=0, atol=0
    )
    torch.testing.assert_close(
        row_major.edge_attr, column_major.edge_attr, rtol=0, atol=0
    )


def test_fip_canonical_graph_identity_and_independent_initialization(tmp_path):
    # Isolate the historical pickle module names from other example imports.
    base = (
        Path(__file__).resolve().parents[1]
        / "examples/mechanics/fatigue_indicator_prediction"
    )
    (tmp_path / "preparation.json").write_text(
        json.dumps({"full_initial_state_sha256": "published"})
    )
    script = """
import os
from pathlib import Path
import torch
import paths
import fixed_joint as recipe

root = Path(os.environ["FIP_DATA_ROOT"])
expected = root / paths.RAW_GRAPH
for value in [paths.RAW_GRAPH, "/old/research/" + paths.RAW_GRAPH]:
    assert paths.rebase_path(value) == expected
for value in ["/tmp/other.pt", "other.pt", "prefix" + paths.RAW_GRAPH]:
    try:
        paths.rebase_path(value)
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted untracked graph data: " + value)
recipe.make_model = lambda cfg, seed: torch.nn.Linear(1, 1)
recipe.joint.state_hash = lambda model: "current"
inp = dict(cfg={}, part={"initialization_seed": 1}, source=root,
           prep={"full_initial_state_sha256": "regenerated"})
_, record = recipe.construct(inp, "G", torch.device("cpu"))
assert record["initial_state_sha256"] == "current"
assert record["preparation_initial_state_sha256"] == "regenerated"
assert record["published_initial_state_sha256"] == "published"
assert record["preprocessing"] == "regenerated"
"""
    env = os.environ.copy()
    env.update(
        FIP_DATA_ROOT=str(tmp_path),
        FIP_PREPARED_ROOT=str(tmp_path / "regenerated"),
        PYTHONPATH=str(base) + os.pathsep + env.get("PYTHONPATH", ""),
        CUDA_VISIBLE_DEVICES="-1",
    )
    result = subprocess.run(
        [sys.executable, "-c", script], env=env, text=True, capture_output=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_cp_graph_split_matches_historical_order_and_rejects_duplicates():
    records = sorted(
        (
            f"vf{vf}_{part}x{part}_SVE{parent}_{part}x{part}_{block}.pt",
            (vf / 100, parent, part, block, vf / 100),
        )
        for vf in (10, 45, 90)
        for parent in range(1, 31)
        for part in (1, 2, 4, 8)
        for block in range(part * part)
    )
    records = [records[i] for i in np.random.default_rng(42).permutation(len(records))]
    graphs = [Data(graph_attr=torch.tensor([attrs])) for _, attrs in records]
    actual = cp._graph_stratified_split(graphs)
    # Independent oracle: executed original CP2D.py on these source identities.
    expected = {
        "train": (6885, ["vf10_1x1_SVE22_1x1_0.pt", "vf10_1x1_SVE24_1x1_0.pt"]),
        "val": (381, ["vf10_1x1_SVE12_1x1_0.pt", "vf45_1x1_SVE3_1x1_0.pt"]),
        "test": (384, ["vf10_1x1_SVE25_1x1_0.pt", "vf10_1x1_SVE8_1x1_0.pt"]),
    }
    for split, (count, names) in expected.items():
        assert len(actual[split]) == count
        assert [records[i][0] for i in actual[split][:2]] == names
    combined = sum(actual.values(), [])
    assert len(combined) == len(set(combined)) == 7650
    with pytest.raises(ValueError, match="Duplicate graph identity"):
        cp._graph_stratified_split([graphs[0], graphs[0]])


def test_cp_table3_ranks_both_curves_together():
    from examples.mechanics.publication_metrics import table3_worst_five

    y = np.tile(np.arange(1.0, 49.0), (7, 1))
    p = y.copy()
    p[0, 24:] += 12
    for row in range(1, 7):
        p[row, :24] += row + 6
    report = table3_worst_five(y, p, list("abcdefg"))
    assert report["source_ids_largest_error_first"] == ["g", "a", "f", "e", "d"]
    assert report["direction"]["x"]["mae_mpa"] == pytest.approx(8.4)
    assert report["direction"]["y"]["mae_mpa"] == pytest.approx(2.4)
    assert report["direction"]["x"]["nrmse_peak_percent"] == pytest.approx(
        100 * np.sqrt((0 + 9**2 + 10**2 + 11**2 + 12**2) / 5) / 24
    )


def test_micro_table_uses_complete_geometries_and_physical_ratios():
    from examples.mechanics.publication_metrics import micro_table2

    logs = [1, 2, 3, -1, -2, -3]
    ids, truth = [], []
    for row in (10, 11, 12):
        for slot, log_ratio in enumerate(logs):
            if row == 10 and slot == 0:
                continue
            ids.append(f"{row}/log10_ratio={log_ratio}")
            truth.append(np.arange(1.0, 5.0) * row + slot)
    y = np.array(truth)
    p = y.copy()
    p[:5] += 1e6
    report = micro_table2(y, p, ids)
    assert report["complete_geometries"] == 2
    assert report["retained_graphs"] == 12
    assert report["excluded_source_ids"] == ids[:5]
    assert list(report["by_modulus_ratio"]) == [
        "0.001",
        "0.01",
        "0.1",
        "10",
        "100",
        "1000",
    ]
    for metrics in report["by_modulus_ratio"].values():
        assert metrics["n_geometries"] == 2
        assert metrics["mae"] == 0
        assert metrics["mean_component_r2"] == 1


def test_voronoi_historical_diagnostic_keeps_heads_and_excludes_beta():
    from examples.mechanics.publication_metrics import (
        component_r2,
        voronoi_figure14,
    )

    y = np.arange(1.0, 29.0).reshape(4, 7)
    pn = np.arange(0.1, 2.9, 0.1).reshape(4, 7)
    scale = np.array([2, 3, 4, 5, 6, 7, 8])
    offset = np.arange(7)
    p = pn * scale + offset
    report = voronoi_figure14(
        {"y_true": y, "y_pred": p, "normalized_prediction": pn},
        {"y_range": scale, "y_min": offset},
    )
    broadcast = pn[:, 3:4] * scale[3:] + offset[3:]
    np.testing.assert_allclose(
        report["historical_broadcast_c11_r2"], component_r2(y[:, 3:], broadcast)
    )
    np.testing.assert_allclose(
        report["correct_distinct_head_r2"], component_r2(y[:, 3:], p[:, 3:])
    )
    expected = 1 - np.sum((p[:, :2] - y[:, :2]) ** 2) / np.sum(
        (y[:, :2] - y[:, :2].mean()) ** 2
    )
    assert report["correct_pooled_strength_r2"] == pytest.approx(expected)
    # Beta is neither an active strength target nor part of the historical plot.
    y[:, 2], p[:, 2] = 1e10, -1e10
    again = voronoi_figure14(
        {"y_true": y, "y_pred": p, "normalized_prediction": pn},
        {"y_range": scale, "y_min": offset},
    )
    assert again == report


def test_publication_diagnostics_validate_cohort_and_undefined_ratios():
    from examples.mechanics.publication_metrics import (
        json_finite,
        table3_worst_five,
        validate_protocol,
    )

    report = json_finite(
        table3_worst_five(np.zeros((5, 48)), np.zeros((5, 48)), list("abcde"))
    )
    json.dumps(report, allow_nan=False)
    assert report["direction"]["x"]["r2"] is None
    assert report["direction"]["x"]["nrmse_peak_percent"] is None
    prepared = {
        "example": "crystal_plasticity_multitask",
        "normalization": {"mode": "historical"},
        "split_protocol": "graph-stratified",
        "splits": dict(train=range(6885), val=range(381), test=range(384)),
    }
    validate_protocol(prepared, "val-test")
    with pytest.raises(ValueError, match="val-test"):
        validate_protocol(prepared, "test")
    prepared["splits"]["test"] = range(383)
    with pytest.raises(ValueError, match="complete historical cohort"):
        validate_protocol(prepared, "val-test")


def test_fip_aggregation_pools_folds_and_rejects_misaligned_truth(tmp_path):
    """Six cases in uneven folds distinguish pooled-repeat scoring from fold averaging."""
    from examples.mechanics.fatigue_indicator_prediction.aggregate import aggregate

    cases = ["lcf_fs", "lcf_wp", "hcf_fs", "hcf_wp"]
    splits = ([0], [1], [2], [3], [5, 4])
    partitions = []
    for repeat in range(2):
        for fold, ids in enumerate(splits):
            path = tmp_path / f"repeat{repeat}_fold{fold}"
            path.mkdir()
            (path / "recipe.json").write_text(
                json.dumps({"repeat": repeat, "fold": fold, "arm": "G"})
            )
            target = np.repeat(np.asarray(ids, dtype=float)[:, None], 4, axis=1)
            partitions.append({"repeat": repeat, "fold": fold, "evaluation": ids})
            np.savez(
                path / "predictions.npz",
                cases=cases,
                dataset_idx=ids,
                y_true=target,
                direct_prediction=target + (repeat + 1),
                calibrated_bridge=target,
            )
    report = aggregate(tmp_path, partitions)
    assert report["n_physical_sves"] == 6
    assert report["held_out_predictions"] == 12
    r2 = report["routes"]["direct_prediction"]["r2"]
    expected = 1 - 6 * np.asarray((1, 4)) / 17.5
    np.testing.assert_allclose(r2["mean"], expected.mean())
    np.testing.assert_allclose(r2["sample_sd"], expected.std(ddof=1))
    np.testing.assert_array_equal(
        report["routes"]["calibrated_bridge"]["r2"]["mean"], np.ones(4)
    )

    path = tmp_path / "repeat1_fold4/predictions.npz"
    with np.load(path) as archive:
        fields = {k: archive[k].copy() for k in archive.files}
    fields["y_true"] = fields["y_true"][::-1]
    np.savez(path, **fields)
    try:
        aggregate(tmp_path, partitions)
    except ValueError as exc:
        assert "aligned truth" in str(exc)
    else:
        raise AssertionError("Accepted swapped truth for the same SVE IDs")

    fields["y_true"] = fields["y_true"][::-1]
    np.savez(path, **fields)
    metadata = path.with_name("recipe.json")
    metadata.write_text(json.dumps({"repeat": 1, "fold": 4, "arm": "GM"}))
    with pytest.raises(ValueError, match="unexpected arm"):
        aggregate(tmp_path, partitions)
    metadata.unlink()
    with pytest.raises(ValueError, match="Missing run provenance"):
        aggregate(tmp_path, partitions)

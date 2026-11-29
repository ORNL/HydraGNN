"""Shared preparation, fitting and physical-unit evaluation for mechanics PNA examples."""

import argparse
import hashlib
import importlib
import json
import os
import platform
import random
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DistributedSampler
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.utils import degree

from hydragnn.models import create_model
from hydragnn.models.utils import update_multibranch_heads

EXAMPLES = {
    "micro2d": "fiber_composites.micro2d",
    "phase_field_damage": "fiber_composites.phase_field_damage",
    "voronoi_damage": "fiber_composites.voronoi_damage",
    "crystal_plasticity_multitask": "crystal_plasticity_multitask",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def source_provenance():
    """Bind a run to source bytes, including an uncommitted integration checkout."""
    root = Path(__file__).resolve().parents[2]
    files = []
    for directory in (root / "hydragnn", root / "examples/mechanics"):
        files.extend(
            p
            for p in directory.rglob("*")
            if p.is_file() and p.suffix in (".py", ".json")
        )
    records = {p.relative_to(root).as_posix(): sha256(p) for p in sorted(files)}
    digest = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    return {"digest": digest, "files": records}


def versions():
    import sklearn
    import torch_geometric

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        torch_geometric=torch_geometric.__version__,
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        git_commit=commit,
        source=source_provenance(),
    )


def validate_prepared(prepared):
    graphs = prepared["graphs"]
    if not graphs:
        raise ValueError("No graphs")
    dim = sum(prepared["head_dims"])
    seen = set()
    for name in ("train", "val", "test"):
        ids = prepared["splits"][name]
        if not ids or len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError(f"Empty, repeated or overlapping {name} indices")
        seen.update(ids)
    if seen != set(range(len(graphs))):
        raise ValueError("Every graph must belong to exactly one split")
    for g in graphs:
        if g.y.shape != (1, dim) or g.x.shape[0] != g.num_nodes:
            raise ValueError("Target or node shape mismatch")
        if any(
            not torch.isfinite(getattr(g, k)).all()
            for k in ("x", "y", "pos", "edge_attr")
        ):
            raise ValueError("Nonfinite prepared graph")
        if g.edge_index.numel() and (
            g.edge_index.min() < 0 or g.edge_index.max() >= g.num_nodes
        ):
            raise ValueError("Invalid graph edge")
    if len(prepared["source_ids"]) != len(graphs):
        raise ValueError("Source identity count differs from graph count")


def prepare(args, module):
    kwargs = {}
    if args.example == "crystal_plasticity_multitask":
        kwargs = dict(
            normalization=args.normalization,
            labels_csv=args.labels_csv,
            split_protocol=args.cp_split,
        )
    if args.example == "micro2d":
        kwargs["physical_reference"] = args.physical_reference
        kwargs["contrast_encoding"] = args.contrast_encoding
    if args.example == "voronoi_damage":
        kwargs["feature_layout"] = args.feature_layout
    prepared = module.prepare(args.data_root, **kwargs)
    validate_prepared(prepared)
    prepared["example"] = args.example
    prepared["schema_version"] = 1
    prepared["environment"] = versions()
    metadata = {k: v for k, v in prepared.items() if k != "graphs"}
    dump(args.out / "preparation.json", metadata)
    prepared["graphs"] = [g.to_dict() for g in prepared["graphs"]]
    torch.save(prepared, args.out / "prepared.pt")
    print(
        json.dumps(
            dict(
                example=args.example,
                graphs=len(prepared["graphs"]),
                split_counts={k: len(v) for k, v in prepared["splits"].items()},
                prepared_sha256=sha256(args.out / "prepared.pt"),
            )
        ),
        flush=True,
    )


def load_prepared(path, example):
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if raw["example"] != example or raw["schema_version"] != 1:
        raise ValueError("Prepared data belongs to a different example/schema")
    raw["graphs"] = [Data.from_dict(g) for g in raw["graphs"]]
    validate_prepared(raw)
    return raw


def degree_histogram(graphs):
    hist = torch.zeros(1, dtype=torch.long)
    for g in graphs:
        counts = degree(g.edge_index[1], num_nodes=g.num_nodes, dtype=torch.long)
        addition = torch.bincount(counts)
        if len(addition) > len(hist):
            hist = torch.nn.functional.pad(hist, (0, len(addition) - len(hist)))
        hist[: len(addition)] += addition
    return hist


def model_for(config, prepared):
    m, t = config["model"], config["train"]
    heads = update_multibranch_heads(
        {
            "graph": {
                "num_sharedlayers": m["shared_layers"],
                "dim_sharedlayers": m["shared_dim"],
                "num_headlayers": len(m["head_layers"]),
                "dim_headlayers": m["head_layers"],
            }
        }
    )
    if m["output_dims"] != prepared["head_dims"]:
        raise ValueError("Configuration head dimensions differ from prepared targets")
    hist = degree_histogram(
        [prepared["graphs"][i] for i in prepared["splits"]["train"]]
    )
    model = create_model(
        mpnn_type="PNA",
        input_dim=m["input_dim"],
        hidden_dim=m["hidden_dim"],
        output_dim=m["output_dims"],
        pe_dim=0,
        global_attn_engine="",
        global_attn_type="",
        global_attn_heads=1,
        output_type=["graph"] * len(m["output_dims"]),
        output_heads=heads,
        activation_function=m["activation"],
        loss_function_type=t["loss"],
        task_weights=t["weights"],
        num_conv_layers=m["num_conv_layers"],
        edge_dim=m["edge_dim"],
        pna_deg=hist,
        graph_pooling="mean",
        use_gpu=False,
        initialization_seed=m.get("initialization_seed", 0),
    )
    return model, hist


def loader(graphs, indices, batch_size, epoch=None, seed=0):
    data = [graphs[i] for i in indices]
    sampler = None
    if epoch is not None:
        sampler = DistributedSampler(
            data,
            num_replicas=1,
            rank=0,
            shuffle=True,
            seed=seed,
            drop_last=False,
        )
        sampler.set_epoch(epoch)
    return DataLoader(
        data,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=0,
    )


def objective(model, predictions, batch, dims):
    targets = batch.y.reshape(batch.num_graphs, sum(dims)).split(dims, dim=1)
    return sum(
        weight * model.loss_function(pred, target)
        for weight, pred, target in zip(
            model.loss_weights, predictions, targets, strict=True
        )
    )


def epoch_loss(model, batches, dims, device, optimizer=None):
    model.train(optimizer is not None)
    total, count = 0.0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for batch in batches:
            batch = batch.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            loss = objective(model, model(batch), batch, dims)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite loss")
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total += float(loss.detach()) * batch.num_graphs
            count += batch.num_graphs
    return total / count


def inverse(values, normalization):
    values = values.astype(np.float64)
    if "y" in normalization:
        return (
            values * np.asarray(normalization["y"]["scale"])
            + normalization["y"]["mean"]
        )
    if normalization.get("kind") == "minmax":
        return values * np.asarray(normalization["y_range"]) + normalization["y_min"]
    return values


def regression_metrics(y, p):
    error = p - y
    total = np.sum((y - y.mean(0)) ** 2, axis=0)
    r2 = np.full(total.shape, np.nan)
    np.divide(np.sum(error**2, axis=0), total, out=r2, where=total > 0)
    r2 = 1 - r2
    return {
        "mae": np.mean(abs(error), axis=0).tolist(),
        "rmse": np.sqrt(np.mean(error**2, axis=0)).tolist(),
        "r2": [float(v) if np.isfinite(v) else None for v in r2],
    }


def evaluate(model, prepared, config, out, device, subset="test", publication=False):
    if publication:
        from .publication_metrics import validate_protocol

        validate_protocol(prepared, subset)
    indices = (
        prepared["splits"]["val"] + prepared["splits"]["test"]
        if subset == "val-test"
        else prepared["splits"][subset]
    )
    predictions, truth = [], []
    normalized = 0.0
    model.eval()
    with torch.no_grad():
        for batch in loader(prepared["graphs"], indices, config["train"]["batch_size"]):
            truth.append(batch.y.numpy())
            batch = batch.to(device)
            pred = model(batch)
            normalized += (
                float(objective(model, pred, batch, prepared["head_dims"]))
                * batch.num_graphs
            )
            predictions.append(torch.cat(pred, dim=1).cpu().numpy())
    yn, pn = np.concatenate(truth), np.concatenate(predictions)
    y, p = inverse(yn, prepared["normalization"]), inverse(
        pn, prepared["normalization"]
    )
    physical_micro = prepared["example"] == "micro2d" and prepared["normalization"].get(
        "physical_reference_supplied", False
    )
    if physical_micro:
        from examples.mechanics.fiber_composites.micro2d.prepare_physical_reference import (
            matrix,
            flatten,
        )

        baseline = np.concatenate(
            [prepared["graphs"][i].physical_baseline.numpy() for i in indices]
        )
        y = np.concatenate(
            [prepared["graphs"][i].physical_target.numpy() for i in indices]
        )
        p = flatten(matrix(baseline) @ (np.eye(3) - matrix(pn.astype(np.float64))))
    result = {
        "source_ids": np.asarray([prepared["source_ids"][i] for i in indices]),
        "y_true": y,
        "y_pred": p,
        "normalized_truth": yn,
        "normalized_prediction": pn,
    }
    report = {
        "subset": subset,
        "n_graphs": len(indices),
        "units": (
            "DEM residual coefficients"
            if prepared["normalization"].get("kind") == "dem_residual"
            and not physical_micro
            else "source physical units"
        ),
        "heads": {},
    }
    start = 0
    for name, dim, weight in zip(
        prepared["head_names"],
        prepared["head_dims"],
        model.loss_weights,
        strict=True,
    ):
        report["heads"][name] = {
            "loss_weight": weight,
            **regression_metrics(y[:, start : start + dim], p[:, start : start + dim]),
        }
        start += dim
    report["normalized_objective"] = normalized / len(indices)
    report["preparation_protocol"] = {
        "split": prepared.get("split_protocol"),
        "contrast_encoding": prepared["normalization"].get("contrast_encoding"),
        "normalization": prepared["normalization"].get(
            "mode", prepared["normalization"].get("kind")
        ),
    }
    if prepared["example"] == "crystal_plasticity_multitask":
        attrs = np.concatenate(
            [prepared["graphs"][i].graph_attr.numpy() for i in indices]
        )
        result["graph_attr"] = attrs
        report["strata"] = {}
        for axis, column in (("volume_fraction", 0), ("partition", 2)):
            for value in np.unique(attrs[:, column]):
                mask = attrs[:, column] == value
                report["strata"][f"{axis}={float(value):.4g}"] = regression_metrics(
                    y[mask], p[mask]
                )
        for j, direction in enumerate(("x", "y")):
            strain = np.concatenate(
                [
                    getattr(prepared["graphs"][i], "strain_" + direction).numpy()
                    for i in indices
                ]
            )
            result["strain_" + direction] = strain
            true_curve, pred_curve = (
                y[:, j * 24 : (j + 1) * 24],
                p[:, j * 24 : (j + 1) * 24],
            )
            peak = np.maximum(np.max(abs(true_curve), axis=1), np.finfo(float).eps)
            report["heads"]["stress_strain_" + direction]["peak_normalized_rmse"] = (
                float(
                    np.mean(
                        np.sqrt(np.mean((pred_curve - true_curve) ** 2, axis=1)) / peak
                    )
                )
            )
    np.savez_compressed(out / "predictions.npz", **result)
    dump(out / "metrics.json", report)
    if publication:
        from .publication_metrics import publication_report

        dump(
            out / "publication_diagnostics.json",
            publication_report(prepared, result, subset),
        )
    return report


def legacy_state_dict(state, example, module):
    if example == "crystal_plasticity_multitask":
        return module.legacy_state_dict(state)
    result = {}
    for name, value in state.items():
        name = name.removeprefix("module.")
        # The fiber release predates HydraGNN's named branches.
        if name.startswith("graph_shared.") and not name.startswith(
            "graph_shared.branch-"
        ):
            name = name.replace("graph_shared.", "graph_shared.branch-0.", 1)
        name = re.sub(r"^heads_NN\.(\d+)\.(\d+)\.", r"heads_NN.\1.branch-0.\2.", name)
        if name in result:
            raise ValueError("Legacy checkpoint key collision")
        result[name] = value
    return result


def train(args, prepared, config):
    t = config["train"]
    random.seed(t["seed"])
    np.random.seed(t["seed"])
    torch.manual_seed(t["seed"])
    model, hist = model_for(config, prepared)
    model = model.to(args.device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"]
    )
    if t.get("selection", "final") != "final":
        raise ValueError(
            "These historical recipes select final weights; best weights are saved separately"
        )
    schedule = t.get("scheduler", {})
    if schedule.get("type", "ReduceLROnPlateau") != "ReduceLROnPlateau":
        raise ValueError("Only the historical ReduceLROnPlateau schedule is supported")
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=schedule.get("mode", "min"),
        factor=schedule.get("factor", 0.5),
        patience=schedule.get("patience", 5),
        min_lr=t["min_lr"],
    )
    best, counter = float("inf"), 0
    history = []
    epochs = args.epochs if args.epochs is not None else t["epochs"]
    data_digest = sha256(args.prepared)
    dump(args.out / "config.json", config)
    dump(args.out / "environment.json", versions())
    for epoch in range(epochs):
        begin = time.monotonic()
        losses = {}
        for split in ("train", "val"):
            batches = loader(
                prepared["graphs"],
                prepared["splits"][split],
                t["batch_size"],
                epoch,
                t.get("sampler_seed", 0),
            )
            losses[split] = epoch_loss(
                model,
                batches,
                prepared["head_dims"],
                args.device,
                optimizer if split == "train" else None,
            )
        learning_rate = optimizer.param_groups[0]["lr"]
        scheduler.step(losses["val"])
        improved = losses["val"] < best
        if losses["val"] > best:
            counter += 1
        else:
            counter = 0
            best = losses["val"]
        history.append(
            dict(
                epoch=epoch,
                **losses,
                learning_rate=learning_rate,
                seconds=time.monotonic() - begin,
            )
        )
        state = dict(
            model_state_dict=model.state_dict(),
            optimizer_state_dict=optimizer.state_dict(),
            epoch=epoch,
            config=config,
            prepared_sha256=data_digest,
            degree_histogram=hist.tolist(),
            example=args.example,
            normalization=prepared["normalization"],
        )
        torch.save(state, args.out / "final.pt")
        if improved:
            torch.save(state, args.out / "best_validation.pt")
        dump(args.out / "history.json", history)
        print(json.dumps(history[-1]), flush=True)
        if t.get("early_stopping") and counter >= int(t["early_stopping"]):
            break
    report = evaluate(model, prepared, config, args.out, args.device)
    dump(
        args.out / "run.json",
        dict(
            example=args.example,
            epochs_completed=len(history),
            paper_duration=epochs == t["epochs"],
            selection="final",
            prepared_sha256=data_digest,
            normalized_test_objective=report["normalized_objective"],
        ),
    )


def main(example):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "train", "evaluate"))
    p.add_argument("--data-root", type=Path)
    p.add_argument("--labels-csv", type=Path)
    p.add_argument(
        "--physical-reference",
        type=Path,
        help="Micro2D compact FEM/DEM reference created by prepare_physical_reference.py",
    )
    p.add_argument(
        "--normalization",
        choices=("historical", "train-only"),
        default="historical",
    )
    p.add_argument(
        "--feature-layout",
        choices=("revised", "paper"),
        default="revised",
        help="Voronoi CSV layout; revised exports are mapped to the trained paper schema",
    )
    p.add_argument(
        "--cp-split",
        choices=("parent-sve", "graph-stratified"),
        default="parent-sve",
        help="CP2D parent-disjoint recipe or historical Table 3 graph split",
    )
    p.add_argument(
        "--contrast-encoding",
        choices=("published", "revised"),
        default="published",
        help="Micro2D original new_2d inputs or later new_2d_rev sign convention",
    )
    p.add_argument("--prepared", type=Path)
    p.add_argument("--config", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument(
        "--legacy",
        action="store_true",
        help="Load the paper's external legacy checkpoint",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--publication-diagnostics",
        action="store_true",
        help="Write separate historical table/figure metrics; evaluate only",
    )
    p.add_argument(
        "--subset",
        choices=("train", "val", "test", "val-test"),
        default="test",
        help="Evaluation subset; val-test reproduces the PFD parity plot population",
    )
    p.add_argument(
        "--epochs",
        type=int,
        help="Override duration for an explicitly labeled smoke run",
    )
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    args.example = example
    if args.publication_diagnostics and args.command != "evaluate":
        p.error("--publication-diagnostics requires evaluate")
    if args.command == "prepare" and not args.data_root:
        p.error("prepare requires --data-root")
    if args.command != "prepare" and not args.prepared:
        p.error("train/evaluate require --prepared")
    if args.command == "evaluate" and not args.checkpoint:
        p.error("evaluate requires --checkpoint")
    if args.epochs is not None and args.epochs < 1:
        p.error("--epochs must be positive")
    if example != "crystal_plasticity_multitask" and args.normalization != "historical":
        p.error(
            "--normalization train-only is supported only by crystal_plasticity_multitask"
        )
    torch.set_num_threads(args.threads)
    module = importlib.import_module(
        "examples.mechanics." + EXAMPLES[example] + ".data"
    )
    args.out.mkdir(parents=True, exist_ok=False)
    if args.command == "prepare":
        prepare(args, module)
        return
    prepared = load_prepared(args.prepared, example)
    path = args.config or Path(module.__file__).with_name("paper_config.json")
    config = json.loads(path.read_text())
    if args.command == "train":
        train(args, prepared, config)
        return
    if (
        args.legacy
        and example == "crystal_plasticity_multitask"
        and prepared["normalization"]["mode"] != "historical"
    ):
        raise ValueError(
            "The historical CP2D checkpoint requires historical normalization"
        )
    if args.legacy and example == "crystal_plasticity_multitask":
        known_protocol = {
            "58ef3e88026895917f5e28baf99ddf6ebb988a362feb21afdc7349e12b5f2940": "parent-sve",
            "88eb9ec5fd584e9916d200c870a8862339f0cbdad3aa1d7937477c049ebb8bfe": "graph-stratified",
        }.get(sha256(args.checkpoint))
        if (
            known_protocol
            and prepared.get("split_protocol", "parent-sve") != known_protocol
        ):
            raise ValueError("Known historical checkpoint requires " + known_protocol)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not args.legacy:
        if state["example"] != example or state["prepared_sha256"] != sha256(
            args.prepared
        ):
            raise ValueError("Checkpoint and prepared dataset identities differ")
        config = state["config"]
    model, _ = model_for(config, prepared)
    weights = state["model_state_dict"]
    if args.legacy:
        weights = legacy_state_dict(weights, example, module)
    model.load_state_dict(weights, strict=True)
    report = evaluate(
        model.to(args.device),
        prepared,
        config,
        args.out,
        args.device,
        args.subset,
        publication=args.publication_diagnostics,
    )
    dump(
        args.out / "evaluation.json",
        dict(
            checkpoint_sha256=sha256(args.checkpoint),
            strict_load=True,
            legacy=args.legacy,
            prepared_sha256=sha256(args.prepared),
            subset=args.subset,
            publication_diagnostics=args.publication_diagnostics,
            normalized_objective=report["normalized_objective"],
        ),
    )
    print(json.dumps(report), flush=True)

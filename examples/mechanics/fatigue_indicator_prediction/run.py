"""Prepare, train, evaluate or replay the submitted fixed-duration FIP model."""

import argparse
import copy
import dataclasses
import json
import os
import pickle
import hashlib
import platform
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
import dataset
import fixed_joint as recipe
import outputs
from paths import data_path, RAW_GRAPH


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def provenance():
    root = Path(__file__).resolve().parents[3]
    files = []
    for folder in (root / "hydragnn", Path(__file__).parent):
        files.extend(
            p for p in folder.rglob("*") if p.is_file() and p.suffix in (".py", ".json")
        )
    records = {p.relative_to(root).as_posix(): recipe.sha(p) for p in sorted(files)}
    return dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        source_sha256=records,
        source_digest=hashlib.sha256(
            json.dumps(records, sort_keys=True).encode()
        ).hexdigest(),
    )


def prepare(args):
    """Refit every preprocessing operation on the published fitting IDs."""
    part = recipe.load_partition(args.repeat, args.fold)
    cfg = json.loads((Path(__file__).parent / "paper_config.json").read_text())
    fields = {
        f.name
        for f in dataclasses.fields(dataset.FIPDataset)
        if f.init and not f.name.startswith("_")
    }
    kwargs = {k: v for k, v in cfg["Recipe"].items() if k in fields}
    kwargs.update(seed=part["partition_seed"], pt_path=str(data_path(RAW_GRAPH)))
    ds = dataset.FIPDataset(**kwargs)
    ds._load()
    ds.splits = dataset.FIPSplits(part["fitting"], part["stopping"], part["evaluation"])
    sets = [set(part[k]) for k in ("fitting", "stopping", "evaluation")]
    if len(ds._raw) != 940 or set.union(*sets) != set(range(940)):
        raise ValueError("The published FIP cohort consists of 940 SVEs")
    if any(sets[i] & sets[j] for i in range(3) for j in range(i)):
        raise ValueError("FIP fitting/stopping/evaluation identities overlap")
    ds._fit_scalers()
    ids = np.asarray(part["fitting"] + part["stopping"], dtype=np.int64)
    raw = np.asarray(
        [
            [
                ds._pergraph_target_raw_by_source(ds._raw[int(i)], c + "_pergraph_max")
                for c in recipe.CASES
            ]
            for i in ids
        ]
    )
    graphs = [ds._transform(ds._raw[int(i)]) for i in ids]
    buckets = np.asarray([int(g.size_bucket[0]) for g in graphs])
    n = len(part["fitting"])
    grain = np.concatenate(
        [
            np.column_stack(
                [
                    getattr(ds._raw[int(i)], c + "_fip_dist")[:, 0].numpy()
                    for c in recipe.CASES
                ]
            )
            for i in part["fitting"]
        ]
    )
    target = args.out / f"repeat{args.repeat}_fold{args.fold}"
    target.mkdir(parents=True, exist_ok=False)
    np.savez(
        target / "fitting_statistics.npz",
        dataset_idx=ids,
        size_bucket=buckets,
        mean_by_size=np.stack([raw[:n][buckets[:n] == b].mean(0) for b in range(5)]),
        sd_by_size=np.stack(
            [raw[:n][buckets[:n] == b].std(0, ddof=0) for b in range(5)]
        ),
        checkpoint_variance_by_size=np.stack(
            [raw[:n][buckets[:n] == b].var(0, ddof=1) for b in range(5)]
        ),
        grain_case_sd=grain.astype(np.float64).std(0, ddof=0),
        permutations=np.stack(
            [
                np.random.default_rng(
                    2026100601 + args.repeat * 100 + args.fold + e * 1000
                ).permutation(n)
                for e in range(recipe.EPOCHS)
            ]
        ),
    )
    model = recipe.make_model(cfg, part["initialization_seed"])
    dump(
        target / "preparation.json",
        dict(
            partition=part,
            full_initial_state_sha256=recipe.joint.state_hash(model),
            all_preprocessing_fitted_on_fitting_ids_only=True,
            original_source_config=cfg,
        ),
    )
    slim = copy.copy(ds)
    slim._raw, slim._processed = [], []
    with (target / "fitted_preprocessing.pkl").open("wb") as f:
        pickle.dump(slim, f)
    print(
        json.dumps({"prepared": str(target), "counts": [len(s) for s in sets]}),
        flush=True,
    )


def metrics(result):
    answer = {}
    for name in (
        "direct_prediction",
        "maximum_predicted_grain",
        "uncalibrated_bridge",
        "calibrated_bridge",
    ):
        if name not in result:
            continue
        y, p = result["y_true"], result[name]
        error = p - y
        answer[name] = {
            "rmse": np.sqrt(np.mean(error**2, axis=0)).tolist(),
            "mae": np.mean(abs(error), axis=0).tolist(),
            "r2": (
                1 - np.sum(error**2, axis=0) / np.sum((y - y.mean(0)) ** 2, axis=0)
            ).tolist(),
        }
    return answer


def evaluate(model, inp, directory):
    stop = outputs.infer(model, inp, "stopping")
    calibration, objects = outputs.calibrators(stop)
    result = outputs.infer(model, inp, "evaluation")
    result["calibrated_bridge"] = outputs.apply_calibration(result, objects)
    np.savez_compressed(directory / "predictions.npz", **result)
    dump(directory / "calibration.json", calibration)
    dump(directory / "metrics.json", metrics(result))
    return result


def input_fingerprints(args):
    return {
        "partitions": recipe.sha(data_path(f"{recipe.FROZEN}/partitions.json")),
        "graphs": recipe.sha(data_path(RAW_GRAPH)),
        **{
            name: recipe.sha(recipe.prepared_path(args.repeat, args.fold, name))
            for name in (
                "fitted_preprocessing.pkl",
                "fitting_statistics.npz",
                "preparation.json",
            )
        },
    }


def validate_checkpoint_identity(state, args, fingerprints):
    for name in ("repeat", "fold", "arm"):
        if state.get(name) != getattr(args, name):
            raise ValueError(f"Checkpoint {name} does not match requested {name}")
    if state.get("input_fingerprints") != fingerprints:
        raise ValueError(
            "Checkpoint data/preprocessing identities differ from this evaluation"
        )


def fit(args):
    inp = recipe.read_inputs(args.repeat, args.fold)
    model, meta = recipe.construct(inp, args.arm, torch.device(args.device))
    fingerprints = input_fingerprints(args)
    optimizer = recipe.optimizer_for(model)
    recipe.seed_training(inp["part"])
    history, best = [], float("inf")
    for epoch in range(args.epochs):
        sums, count = np.zeros(3), 0
        for batch in recipe.loader(
            inp["values"][: inp["n"]], inp["stat"]["permutations"][epoch].tolist()
        ):
            batch = batch.to(args.device)
            sums += recipe.step(model, optimizer, batch) * batch.num_graphs
            count += batch.num_graphs
        score = recipe.stopping(model, inp)
        row = dict(
            epoch=epoch,
            fitting_joint_loss=float(sums[0] / count),
            stopping_joint_loss=score["joint_loss"],
            learning_rate=recipe.LR,
        )
        history.append(row)
        checkpoint = dict(
            model_state_dict=model.state_dict(),
            epoch=epoch,
            stopping_joint_loss=score["joint_loss"],
            repeat=args.repeat,
            fold=args.fold,
            arm=args.arm,
            configuration=inp["cfg"],
            initialization=meta,
            input_fingerprints=fingerprints,
        )
        if score["joint_loss"] < best:
            best = score["joint_loss"]
            torch.save(checkpoint, args.out / "best_joint.pt")
        torch.save(checkpoint, args.out / "final.pt")
        dump(args.out / "history.json", history)
        print(json.dumps(row), flush=True)
    chosen = torch.load(
        args.out / "best_joint.pt", map_location=args.device, weights_only=True
    )
    model.load_state_dict(chosen["model_state_dict"], strict=True)
    evaluate(model, inp, args.out)
    dump(
        args.out / "recipe.json",
        dict(
            repeat=args.repeat,
            fold=args.fold,
            arm=args.arm,
            epochs=args.epochs,
            paper_duration=args.epochs == 120,
            selection="minimum stopping joint loss",
            learning_rate=recipe.LR,
            weight_decay=recipe.WD,
            batch_size=recipe.BATCH,
            initialization=meta,
        ),
    )


def replay(args):
    inp = recipe.read_inputs(args.repeat, args.fold)
    model, meta = recipe.construct(inp, args.arm, torch.device(args.device))
    checkpoint = args.checkpoint or data_path(
        f"final_models/fixed_joint/repeat{args.repeat}_fold{args.fold}/{args.arm}/best_joint.pt"
    )
    fingerprints = input_fingerprints(args)
    if args.checkpoint is None:
        selection = json.loads(
            data_path(
                f"final_models/fixed_joint/repeat{args.repeat}_fold{args.fold}/{args.arm}/selection.json"
            ).read_text()
        )
        if recipe.sha(checkpoint) != selection["candidates"]["best_joint"]["sha256"]:
            raise ValueError(
                "Published checkpoint checksum differs from its selection record"
            )
    state = torch.load(checkpoint, map_location=args.device, weights_only=True)
    if args.checkpoint is not None:
        validate_checkpoint_identity(state, args, fingerprints)
        if state.get("configuration") != inp["cfg"]:
            raise ValueError(
                "Checkpoint configuration differs from the current paper recipe"
            )
    model.load_state_dict(state["model_state_dict"], strict=True)
    if args.limit:
        inp["part"] = copy.deepcopy(inp["part"])
        inp["part"]["evaluation"] = inp["part"]["evaluation"][: args.limit]
    if args.limit is None:
        result = evaluate(model, inp, args.out)
    else:
        result = outputs.infer(model, inp, "evaluation")
        np.savez_compressed(args.out / "predictions.npz", **result)
    report = dict(
        checkpoint_sha256=recipe.sha(checkpoint),
        repeat=args.repeat,
        fold=args.fold,
        arm=args.arm,
        input_fingerprints=fingerprints,
        preprocessing="regenerated" if args.prepared_root else "archived",
        strict_load=True,
        full_evaluation=args.limit is None,
        sves=len(result["dataset_idx"]),
        training=False,
        initialization=meta,
    )
    if args.checkpoint is None:
        ref = outputs.load_npz(
            data_path(
                f"final_models/fixed_joint/repeat{args.repeat}_fold{args.fold}/{args.arm}/endpoints/evaluation.npz"
            )
        )
        positions = [
            int(np.flatnonzero(ref["dataset_idx"] == i)[0])
            for i in result["dataset_idx"]
        ]
        peaks = np.concatenate(
            [
                ref["pred_peak"][ref["offsets"][i] : ref["offsets"][i + 1]]
                for i in positions
            ]
        )
        p_error = float(
            np.max(abs(peaks - result["pred_peak"]) / inp["stat"]["grain_case_sd"])
        )
        buckets = result["size_bucket"]
        g_error = float(
            np.max(
                abs(ref["direct_prediction"][positions] - result["direct_prediction"])
                / inp["stat"]["sd_by_size"][buckets]
            )
        )
        report.update(
            peak_max_error_fitting_sd=p_error,
            direct_max_error_fitting_sd=g_error,
            published_parity_passed=p_error < 1e-4 and g_error < 1e-4,
        )
        if not report["published_parity_passed"]:
            dump(args.out / "replay.json", report)
            raise AssertionError(f"Published checkpoint parity failed: {report}")
    dump(args.out / "replay.json", report)
    print(json.dumps(report), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "train", "evaluate", "replay"))
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--prepared-root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeat", type=int, choices=(0, 1), default=0)
    p.add_argument("--fold", type=int, choices=range(5), default=0)
    p.add_argument("--arm", choices=("G", "GM"), default="G")
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--epochs",
        type=int,
        default=120,
        help="120 for the paper recipe; smaller values only smoke-test",
    )
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--limit", type=int, help="Replay only: limit evaluation SVEs")
    args = p.parse_args()
    if not 1 <= args.epochs <= 120:
        p.error("--epochs must be in 1..120")
    if args.limit is not None and (args.limit < 1 or args.command != "replay"):
        p.error("--limit must be positive and is only available for replay")
    os.environ["FIP_DATA_ROOT"] = str(args.data_root.resolve())
    if args.prepared_root:
        os.environ["FIP_PREPARED_ROOT"] = str(args.prepared_root.resolve())
    else:
        os.environ.pop("FIP_PREPARED_ROOT", None)
    if args.command == "prepare":
        args.out.mkdir(parents=True, exist_ok=True)
        runtime = args.out / f"runtime_{args.repeat}_{args.fold}"
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        runtime = args.out
    dump(
        args.out / ("environment_" + str(args.repeat) + "_" + str(args.fold) + ".json"),
        provenance(),
    )
    recipe.configure_runtime(runtime)
    try:
        {"prepare": prepare, "train": fit, "replay": replay, "evaluate": replay}[
            args.command
        ](args)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()

"""Fixed-duration training kernels for the principal G and mean-pooling GM models."""

import os, sys, random, pickle, json, hashlib, importlib.util

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from pathlib import Path
import numpy as np
import torch
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_mean_pool
from paths import data_path, data_root
import dataset
import kernels as joint
from model import construct as make_model

CASES = ["lcf_fs", "lcf_wp", "hcf_fs", "hcf_wp"]
SIZES = np.asarray([125, 177, 250, 354, 500])
FROZEN = "revision_restart_2026_10_05/new_studies/final_repeated_evaluation"


def load_partition(repeat, fold):
    path = data_path(f"{FROZEN}/partitions.json")
    expected = "a6c7cf5a79114d6fb296a3511b155a43ede3932ebd2d266030925ad6aa9a0c39"
    if sha(path) != expected:
        raise ValueError("FIP partition checksum differs from the published partition")
    return next(
        p
        for p in json.loads(path.read_text())
        if p["repeat"] == repeat and p["fold"] == fold
    )


LR, WD, EPOCHS, BATCH = 0.0001586668862464421, 1e-5, 120, 16


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rng_state():
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state().clone(),
        cuda=(
            [x.clone() for x in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available()
            else []
        ),
    )


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])


def seed_training(part):
    seed = 2026112410 + 10 * int(part["repeat"]) + int(part["fold"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def loader(graphs, order=None):
    return DataLoader(
        graphs,
        batch_size=BATCH,
        shuffle=False,
        sampler=order,
        num_workers=0,
        generator=torch.Generator().manual_seed(20261124),
    )


def components_for(ds):
    result = []
    for c in range(4):
        scaler = ds._scaler_pergraph_y if c == 0 else ds._scaler_aux_pergraph_y[c - 1]
        state = (
            ds._pergraph_target_state
            if c == 0
            else ds._aux_pergraph_target_states[c - 1]
        )
        power = state["power_transformer"]
        result.append(
            dict(
                outer_mean=float(scaler.mean_[0]),
                outer_sd=float(scaler.scale_[0]),
                inner_mean=float(power._scaler.mean_[0]),
                inner_sd=float(power._scaler.scale_[0]),
                lam=float(power.lambdas_[0]),
                clip_low=float(state["z_min_safe"]),
                clip_high=float(state["z_max_safe"]),
                fallback=float(state["y_mean"]),
            )
        )
    return result


def prepared_path(repeat, fold, filename):
    root = os.environ.get("FIP_PREPARED_ROOT")
    if root:
        return Path(root) / f"repeat{repeat}_fold{fold}" / filename
    return data_path(f"{FROZEN}/gnn/repeat{repeat}_fold{fold}/{filename}")


def read_inputs(repeat, fold):
    part = load_partition(repeat, fold)
    source_key = f"{FROZEN}/gnn/repeat{repeat}_fold{fold}"
    source = data_path(source_key)
    prep = json.loads(prepared_path(repeat, fold, "preparation.json").read_text())
    assert prep["partition"] == part
    with prepared_path(repeat, fold, "fitted_preprocessing.pkl").open("rb") as stream:
        ds = pickle.load(stream)
    assert (
        ds.splits.train == part["fitting"]
        and ds.splits.val == part["stopping"]
        and ds.splits.test == part["evaluation"]
    )
    assert ds.graph_attr_source == "size_bucket_onehot"
    indices = []
    for block in ds.use_x_blocks:
        sl = dataset.X_COL_LAYOUT[block]
        indices.extend(range(sl.start, sl.stop))
    assert len(indices) == 32 and indices[19] == dataset.X_COL_LAYOUT["degree"].start
    ds._raw = None
    ds._load()
    assert len(ds._raw) == 940
    # No outer object is transformed or forwarded during preparation/training.
    ids = np.asarray(part["fitting"] + part["stopping"], dtype=np.int64)
    graphs = [ds._transform(ds._raw[int(i)]) for i in ids]
    raw = np.asarray(
        [
            [
                ds._pergraph_target_raw_by_source(
                    ds._raw[int(i)], case + "_pergraph_max"
                )
                for case in CASES
            ]
            for i in ids
        ],
        dtype=np.float64,
    )
    with np.load(data_path(f"{FROZEN}/regressors/raw_truth940.npz")) as archive:
        assert np.array_equal(raw, archive["raw_truth"][ids])
    buckets = np.asarray([int(g.size_bucket[0]) for g in graphs])
    with np.load(prepared_path(repeat, fold, "fitting_statistics.npz")) as archive:
        stat = {k: archive[k].copy() for k in archive.files}
    assert np.array_equal(stat["dataset_idx"], ids)
    n = len(part["fitting"])
    assert stat["permutations"].shape == (EPOCHS, n)
    assert all(
        np.array_equal(np.sort(row), np.arange(n)) for row in stat["permutations"]
    )
    values = joint.build_graphs(
        graphs, raw, buckets, stat["mean_by_size"], stat["sd_by_size"], False
    )
    components = components_for(ds)
    cfg = json.loads((Path(__file__).parent / "paper_config.json").read_text())
    inputs = (
        cfg,
        ds,
        ids,
        graphs,
        raw,
        buckets,
        stat["mean_by_size"],
        stat["sd_by_size"],
        stat["checkpoint_variance_by_size"],
        stat["grain_case_sd"],
        components,
    )
    for index, graph in zip(ids, values):
        observed = np.column_stack(
            [
                getattr(ds._raw[int(index)], case + "_fip_dist")[:, 0].numpy()
                for case in CASES
            ]
        )
        assert np.array_equal(observed.max(0), raw[int(graph.study_position[0])])
    return dict(
        part=part,
        source=source,
        prep=prep,
        cfg=inputs[0],
        ds=ds,
        ids=ids,
        raw=raw,
        buckets=buckets,
        values=values,
        inputs=inputs,
        stat=stat,
        n=n,
        components=components,
    )


def construct(inp, arm, device):
    if arm not in ("G", "GM"):
        raise ValueError(
            "This example supports the principal G model and mean-pooling GM"
        )
    model = make_model(inp["cfg"], inp["part"]["initialization_seed"])
    initial_hash = joint.state_hash(model)
    # Read the released digest independently of any regenerated preparation.
    published = json.loads((inp["source"] / "preparation.json").read_text())
    meta = {
        "initial_state_sha256": initial_hash,
        "preparation_initial_state_sha256": inp["prep"]["full_initial_state_sha256"],
        "published_initial_state_sha256": published["full_initial_state_sha256"],
        "preprocessing": (
            "regenerated" if os.environ.get("FIP_PREPARED_ROOT") else "archived"
        ),
    }
    if arm == "GM":
        model.graph_pooling = "mean"
        model.graph_pool_reduction = "mean"
        model.graph_pool_fn = global_mean_pool
    return model.to(device), meta


def optimizer_for(model):
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WD,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    assert {id(p) for group in optimizer.param_groups for p in group["params"]} == {
        id(p) for p in model.parameters()
    }
    return optimizer


def step(model, optimizer, batch):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    pn, pg = model(batch)
    node = model.loss_function(pn, batch.pn_target)
    graph = model.loss_function(pg, batch.pg_target)
    loss = 0.5 * (node + graph)
    assert bool(torch.isfinite(loss))
    loss.backward()
    assert bool(
        torch.isfinite(
            torch.cat(
                [p.grad.reshape(-1) for p in model.parameters() if p.grad is not None]
            )
        ).all()
    )
    optimizer.step()
    return np.asarray([loss.item(), node.item(), graph.item()])


def stopping(model, inp):
    state, mode = rng_state(), model.training
    device = next(model.parameters()).device
    sums, count, predictions, seen = np.zeros(3), 0, [], []
    try:
        model.eval()
        with torch.no_grad():
            for batch in loader(inp["values"][inp["n"] :]):
                batch = batch.to(device)
                pn, pg = model(batch)
                node = model.loss_function(pn, batch.pn_target)
                graph = model.loss_function(pg, batch.pg_target)
                loss = 0.5 * (node + graph)
                assert all(bool(torch.isfinite(v)) for v in (loss, node, graph))
                sums += batch.num_graphs * np.asarray(
                    [loss.item(), node.item(), graph.item()]
                )
                count += batch.num_graphs
                predictions.append(
                    joint.inverse_graph(
                        pg,
                        batch.size_bucket.flatten().long(),
                        False,
                        inp["stat"]["mean_by_size"],
                        inp["stat"]["sd_by_size"],
                        inp["components"],
                    )
                    .cpu()
                    .numpy()
                )
                seen.extend(batch.study_position.cpu().tolist())
        assert count == 75 and seen == list(range(inp["n"], len(inp["ids"])))
        predictions = np.concatenate(predictions)
        score, cells = joint.selection_score(
            inp["raw"][seen],
            predictions,
            inp["buckets"][seen],
            inp["stat"]["checkpoint_variance_by_size"],
        )
        return dict(
            maximum_score=score,
            joint_loss=float(sums[0] / count),
            node_loss=float(sums[1] / count),
            graph_loss=float(sums[2] / count),
            cells=cells.tolist(),
            predictions=predictions,
        )
    finally:
        model.train(mode)
        restore_rng(state)


def configure_runtime(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.distributed.is_initialized():
        store = torch.distributed.FileStore(
            str((directory / ("gloo_" + str(os.getpid()))).resolve()), 1
        )
        torch.distributed.init_process_group("gloo", store=store, rank=0, world_size=1)

"""Prepare the CP2D grain graphs used by Caliskan et al. (2026).

Feature and target conventions follow ORNL/HydraGNN cp2d_paper at a7b644b and
the historical cp2d_vector/mtl_shared_img experiment.
"""

import csv
import hashlib
import io
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data

HEAD_NAMES = (
    "stress_strain_x",
    "stress_strain_y",
    "out_C11",
    "out_C12",
    "out_C22",
    "out_C33",
    "K_R",
    "G_R",
    "avg_yield",
    "avg_hard",
    "out_yieldx0.002",
    "out_yieldy0.002",
)
HEAD_DIMS = (24, 24, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)
STIFFNESS_NAMES = tuple(f"out_C{i}{j}" for i in range(1, 4) for j in range(1, 4))
SCALAR_NAMES = tuple(name for name in HEAD_NAMES[2:] if name not in {"K_R", "G_R"})
SPLIT_FILE = Path(__file__).with_name("split_by_sve_seed0.json")


def _quat_product(left, right):
    """Hamilton product in scalar-first order."""
    a, b, c, d = left.unbind(dim=-1)
    e, f, g, h = right.unbind(dim=-1)
    return torch.stack(
        (
            a * e - b * f - c * g - d * h,
            a * f + b * e + c * h - d * g,
            a * g - b * h + c * e + d * f,
            a * h + b * g - c * f + d * e,
        ),
        dim=-1,
    )


def _normalize_quat(quat):
    return quat / quat.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def _node_quat(euler):
    phi1, phi, phi2 = (euler * (math.pi / 180.0)).unbind(dim=-1)
    zeros = torch.zeros_like(phi)
    qz1 = torch.stack(
        (torch.cos(0.5 * phi1), zeros, zeros, torch.sin(0.5 * phi1)), dim=-1
    )
    qx = torch.stack((torch.cos(0.5 * phi), torch.sin(0.5 * phi), zeros, zeros), dim=-1)
    qz2 = torch.stack(
        (torch.cos(0.5 * phi2), zeros, zeros, torch.sin(0.5 * phi2)), dim=-1
    )
    return _normalize_quat(_quat_product(_quat_product(qz1, qx), qz2))


def _edge_features(quat, edge_index):
    source, target = edge_index
    unit_quat = _normalize_quat(quat)
    q_i, q_j = unit_quat[source], unit_quat[target]
    angle = 2.0 * torch.acos((q_i * q_j).sum(dim=-1).abs().clamp(-1.0, 1.0))
    conj_i = q_i * q_i.new_tensor([1.0, -1.0, -1.0, -1.0])
    relative = _normalize_quat(_quat_product(q_j, conj_i))
    significant = relative.abs() > 1e-12
    first = significant.to(torch.int64).argmax(dim=1, keepdim=True)
    sign = torch.where(relative.gather(1, first) < 0, -1.0, 1.0)
    return torch.cat((angle[:, None], relative * sign), dim=1)


def _labels_from_csv(path):
    payload = path.read_bytes()
    header = next(csv.reader(io.StringIO(payload.decode("utf-8-sig"))), [])
    required = set(STIFFNESS_NAMES) | set(SCALAR_NAMES)
    bad = sorted(name for name in required if header.count(name) != 1)
    if bad:
        raise ValueError(f"{path} must list each required label once. Check {bad}.")
    return header, hashlib.sha256(payload).hexdigest()


def _graph_from_dict(raw, positions_in_y, label_count):
    pos = raw["pos"].to(torch.float32)
    material = raw["material"].to(torch.float32)
    attrs = raw["graph_attr"].to(torch.float32).flatten()
    edges = raw["edge_index"].to(torch.long)
    raw_y = raw["y"].to(torch.float32).flatten()
    curve_x = raw["stress_strain_x"].to(torch.float32)
    curve_y = raw["stress_strain_y"].to(torch.float32)

    if (
        pos.ndim != 2
        or pos.shape[1] != 2
        or len(pos) == 0
        or material.shape != (len(pos), 5)
    ):
        raise ValueError("Expected pos[N,2] and material[N,5] for at least one grain.")
    if attrs.shape != (5,) or raw_y.numel() != label_count:
        raise ValueError(
            "Graph attributes or scalar targets do not match the data schema."
        )
    if (
        edges.ndim != 2
        or edges.shape[0] != 2
        or (edges.numel() and (edges.min() < 0 or edges.max() >= len(pos)))
    ):
        raise ValueError("Expected edge_index[2,E] with valid grain indices.")
    for curve in (curve_x, curve_y):
        if curve.ndim != 2 or curve.shape[0] != 24 or curve.shape[1] < 2:
            raise ValueError(
                "Expected 24 paired strain and stress values per direction."
            )

    quat = _node_quat(material[:, :3])
    true_vf = attrs[4].expand(len(pos), 1)
    nodes = torch.cat((quat, material[:, 3:5], true_vf), dim=1)

    stiffness = raw_y[[positions_in_y[name] for name in STIFFNESS_NAMES]].reshape(3, 3)
    stiffness = 0.5 * (stiffness + stiffness.T)
    compliance = torch.linalg.inv(
        stiffness + 1e-12 * torch.eye(3, dtype=stiffness.dtype)
    )
    bulk = 1.0 / (compliance[0, 0] + compliance[1, 1] + 2.0 * compliance[0, 1])
    shear = 1.0 / (
        0.5 * (compliance[0, 0] + compliance[1, 1])
        - compliance[0, 1]
        + 0.5 * compliance[2, 2]
    )
    scalars = {name: raw_y[positions_in_y[name]] for name in SCALAR_NAMES}
    scalars.update(K_R=bulk, G_R=shear)
    targets = torch.cat(
        (
            curve_x[:, 1],
            curve_y[:, 1],
            torch.stack([scalars[name] for name in HEAD_NAMES[2:]]),
        )
    )
    data = Data(
        x=nodes,
        pos=pos,
        edge_index=edges,
        edge_attr=_edge_features(quat, edges),
        y=targets.unsqueeze(0),
        dataset_name=torch.tensor([0]),
        graph_attr=attrs.unsqueeze(0),
        strain_x=curve_x[:, 0].unsqueeze(0),
        strain_y=curve_y[:, 0].unsqueeze(0),
    )
    if any(
        not getattr(data, name).isfinite().all()
        for name in ("x", "pos", "edge_attr", "y", "graph_attr", "strain_x", "strain_y")
    ):
        raise ValueError("Graph contains nonfinite model inputs or targets.")
    return data


def _identity(graph):
    vf, parent, partition, block, _ = graph.graph_attr[0].tolist()
    nominal = round(vf, 2)
    if nominal not in {0.10, 0.45, 0.90} or abs(vf - nominal) > 1e-6:
        raise ValueError(f"Unexpected nominal volume fraction {vf}.")
    if parent != int(parent) or partition not in {1, 2, 4, 8} or block != int(block):
        raise ValueError(
            f"Invalid source identifiers {(vf, parent, partition, block)}."
        )
    return nominal, int(parent), int(partition), int(block)


def _fixed_split(graphs, definition):
    groups = defaultdict(list)
    seen = set()
    for index, graph in enumerate(graphs):
        vf, parent, partition, block = _identity(graph)
        key = vf, parent, partition, block
        if key in seen:
            raise ValueError(f"Duplicate graph identity {key}.")
        seen.add(key)
        groups[vf, parent].append((partition, block, index))

    assigned = set()
    result = {}
    for split_name in ("train", "val", "test"):
        indices = []
        group_ids = definition["splits_sve_ids"][split_name]
        for vf_label, parents in sorted(
            group_ids.items(), key=lambda item: float(item[0])
        ):
            for parent in parents:
                key = float(vf_label), int(parent)
                if key in assigned or key not in groups:
                    raise ValueError(
                        f"Missing or repeated parent {key} in split {split_name}."
                    )
                assigned.add(key)
                # Historical CP2D dropped cell_block_idx before sorting, so its
                # stable order within a partition is the shuffled source order.
                indices.extend(
                    index
                    for _, _, index in sorted(
                        groups[key], key=lambda row: (row[0], row[2])
                    )
                )
        if not indices:
            raise ValueError(f"Empty {split_name} split.")
        result[split_name] = indices
    if assigned != groups.keys():
        raise ValueError(
            f"Split omits graph parent groups {sorted(groups.keys() - assigned)}."
        )
    return result


def _graph_stratified_split(graphs):
    """Use graphs in the seed-42 historical permutation order."""
    groups = defaultdict(list)
    seen = set()
    for index, graph in enumerate(graphs):
        identity = _identity(graph)
        if identity in seen:
            raise ValueError(f"Duplicate graph identity {identity}.")
        seen.add(identity)
        nominal_vf, _, partition, _ = identity
        groups[partition, nominal_vf].append(index)
    rng = np.random.default_rng(0)
    split = {"train": [], "val": [], "test": []}
    for key in sorted(groups):
        ids = groups[key]
        rng.shuffle(ids)
        n_train = int(np.round(0.90 * len(ids)))
        n_val = (len(ids) - n_train) // 2
        split["train"].extend(ids[:n_train])
        split["val"].extend(ids[n_train : n_train + n_val])
        split["test"].extend(ids[n_train + n_val :])
    return split


def prepare(
    data_root: Path,
    normalization="historical",
    *,
    labels_csv: Path | None = None,
    split_json: Path = SPLIT_FILE,
    split_protocol: str = "parent-sve",
):
    """Return the prepared graphs, split indices, and reproducibility metadata."""
    if normalization not in {"historical", "train-only"}:
        raise ValueError("Normalization mode must be historical or train-only.")
    if split_protocol not in {"parent-sve", "graph-stratified"}:
        raise ValueError("Unknown CP2D split protocol.")
    data_root = Path(data_root)
    labels_csv = (
        Path(labels_csv) if labels_csv is not None else data_root / "y_labels.csv"
    )
    labels, labels_digest = _labels_from_csv(labels_csv)
    positions_in_y = {name: index for index, name in enumerate(labels)}
    graph_dir = data_root / "graphs"
    if not graph_dir.is_dir():
        graph_dir = data_root
    paths = sorted(graph_dir.glob("*.pt"))
    if not paths:
        raise ValueError(f"No graph .pt files in {graph_dir}.")

    split_contents = Path(split_json).read_bytes()
    definition = json.loads(split_contents)
    shuffled = np.random.default_rng(42).permutation(len(paths))
    graphs, source_ids, manifest = [], [], []
    for offset in shuffled:
        path = paths[offset]
        payload = path.read_bytes()
        raw = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
        try:
            graphs.append(_graph_from_dict(raw, positions_in_y, len(labels)))
        except (KeyError, ValueError, RuntimeError) as exc:
            raise ValueError(f"Unable to prepare {path}: {exc}") from exc
        name = path.relative_to(data_root).as_posix()
        source_ids.append(name)
        manifest.append({"name": name, "sha256": hashlib.sha256(payload).hexdigest()})

    splits = (
        _fixed_split(graphs, definition)
        if split_protocol == "parent-sve"
        else _graph_stratified_split(graphs)
    )
    if normalization == "historical":
        fit_indices = range(len(graphs))
    else:
        fit_indices = splits["train"]
    scalers = {name: StandardScaler() for name in ("x", "pos", "y")}
    for index in fit_indices:
        for name, scaler in scalers.items():
            scaler.partial_fit(getattr(graphs[index], name).numpy())
    for graph in graphs:
        for name, scaler in scalers.items():
            setattr(
                graph,
                name,
                torch.from_numpy(scaler.transform(getattr(graph, name).numpy())),
            )

    return {
        "graphs": graphs,
        "split_protocol": split_protocol,
        "splits": splits,
        "normalization": {
            "mode": normalization,
            **{
                name: {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}
                for name, scaler in scalers.items()
            },
        },
        "head_names": list(HEAD_NAMES),
        "head_dims": list(HEAD_DIMS),
        "source_ids": source_ids,
        "manifest": {
            "graphs": sorted(manifest, key=lambda record: record["name"]),
            "labels": {
                "name": labels_csv.name,
                "sha256": labels_digest,
                "columns": labels,
            },
            "split": (
                {
                    "protocol": split_protocol,
                    "name": Path(split_json).name,
                    "sha256": hashlib.sha256(split_contents).hexdigest(),
                }
                if split_protocol == "parent-sve"
                else {
                    "protocol": split_protocol,
                    "grouping": ["partition", "nominal_volume_fraction"],
                    "source_permutation_seed": 42,
                    "split_seed": 0,
                    "train_fraction": 0.9,
                    "parent_overlap_permitted": True,
                }
            ),
        },
    }


def legacy_state_dict(state):
    """Remap the historical CP2D checkpoint for strict loading in current HydraGNN."""
    remapped_state = {}
    for key, value in state.items():
        modern = key.removeprefix("module.")
        shared = re.fullmatch(r"(graph_shared\.branch-0)\.3\.(weight|bias)", modern)
        head = re.fullmatch(r"(heads_NN\.\d+\.branch-0)\.(3|6)\.(weight|bias)", modern)
        if shared:
            modern = f"{shared[1]}.2.{shared[2]}"
        elif head:
            modern = f"{head[1]}.{int(head[2]) * 2 // 3}.{head[3]}"
        if modern in remapped_state:
            raise ValueError(f"Legacy checkpoint keys collide at {modern}.")
        remapped_state[modern] = value
    return remapped_state

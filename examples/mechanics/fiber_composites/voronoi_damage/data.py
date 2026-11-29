"""Load the Acton 400-SVE full-descriptor interface-damage data."""

import json
import re
from pathlib import Path

import numpy as np

from ..common import graph, result

PAPER_FEATURE_ORDER = [0, 1, 2, 0, 4, 13, 14, 15, 5, 6, 7, 9, 11, 10, 12, 8]

HEAD_NAMES = ["Nfstrength", "Sfstrength", "Beta", "C11", "C12", "C22", "C33"]


def sorted_names(paths, pattern):
    selected = []
    for path in paths:
        match = re.fullmatch(pattern, path.name)
        if match:
            selected.append((int(match.group(1)), path))
    return [path for _, path in sorted(selected)]


def prepare(data_root: Path, *, feature_layout: str = "revised") -> dict:
    if feature_layout not in ("revised", "paper"):
        raise ValueError("feature_layout must be revised or paper")
    root = data_root / "dataset" if (data_root / "dataset").is_dir() else data_root
    ids = []
    inputs = []
    targets = []
    for volume in sorted_names(root.iterdir(), r"v(\d+)"):
        for material in sorted_names(volume.iterdir(), r"m(\d+)"):
            paths = sorted_names(material.glob("SVE*.csv"), r"SVE(\d+)\.csv")
            response = np.loadtxt(
                material / "AllFld_SVE.csv", delimiter=",", dtype=np.float32, ndmin=2
            )
            if response.shape != (len(paths), 13) or not np.isfinite(response).all():
                raise ValueError(
                    f"Unexpected target table in {material}: {response.shape}"
                )
            for path, row in zip(paths, response, strict=True):
                nodes = np.loadtxt(path, delimiter=",", dtype=np.float32, ndmin=2)
                if nodes.shape[1] != 16 or not np.isfinite(nodes).all():
                    raise ValueError(f"Invalid node table: {path}")
                if feature_layout == "revised":
                    # The plotted model used the older 16-column schema. Its
                    # fourth column duplicated centroid x, rather than perimeter.
                    nodes = np.ascontiguousarray(nodes[:, PAPER_FEATURE_ORDER])
                elif not np.array_equal(nodes[:, 0], nodes[:, 3]):
                    raise ValueError(
                        "Paper-layout CSV must contain duplicated centroid x in column 3"
                    )
                ids.append(path.relative_to(root).with_suffix("").as_posix())
                inputs.append(nodes)
                targets.append(np.concatenate([row[3:5] * 1e10, row[5:9], row[11:12]]))

    if len(inputs) != 400:
        raise ValueError(f"Expected 400 SVEs, got {len(inputs)}")
    all_x = np.concatenate(inputs)
    all_y = np.stack(targets)
    x_min = all_x.min(axis=0)
    y_min = all_y.min(axis=0)
    x_range = all_x.max(axis=0) - x_min
    y_range = all_y.max(axis=0) - y_min
    if np.any(x_range <= 0) or np.any(y_range <= 0):
        raise ValueError(
            "The original min-max normalization requires nonconstant columns"
        )

    # Original, explicitly fixed 400-item split permutation from the branch.
    permutation = json.loads(
        Path(__file__).with_name("voronoi_permutation.json").read_text()
    )
    normalized_targets = (all_y - y_min) / y_range
    graphs = []
    for index in permutation:
        nodes = inputs[index]
        graphs.append(
            graph(
                nodes[:, :2] / 100,
                (nodes - x_min) / x_range,
                normalized_targets[index],
                neighbors=10,
                undirected=True,
            )
        )
    normalization = {
        "kind": "minmax",
        "fit_scope": "all samples, historical",
        "x_min": x_min.tolist(),
        "x_range": x_range.tolist(),
        "y_min": y_min.tolist(),
        "y_range": y_range.tolist(),
        "strength_unit_scale": 1e10,
        "input_feature_layout": feature_layout,
        "paper_feature_order_from_revised": PAPER_FEATURE_ORDER,
        "duplicate_centroid_x_preserved": True,
    }
    return result(
        graphs,
        [ids[index] for index in permutation],
        HEAD_NAMES,
        [1] * 7,
        normalization,
        0.9,
    )

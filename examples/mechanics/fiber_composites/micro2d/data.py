"""Load the historical VoidSmall DEM residual export."""

import pickle
from copy import copy
from pathlib import Path

import numpy as np
import torch

from ..common import graph, result

CONTRAST_LOG10 = (1, 2, 3, -1, -2, -3)
EXPORT_NAME = "VoidSmall_data_C_coefs_diff.pkl"


def prepare(
    data_root: Path,
    *,
    physical_reference: Path | None = None,
    contrast_encoding: str = "published",
) -> dict:
    if contrast_encoding not in {"published", "revised"}:
        raise ValueError("Contrast encoding must be published or revised.")
    path = data_root / EXPORT_NAME if data_root.is_dir() else data_root
    with path.open("rb") as source:
        samples = pickle.load(source)
    if len(samples) != 9974:
        raise ValueError(
            f"Expected 9,974 prepared VoidSmall specimens, got {len(samples)}"
        )
    physical = None
    if physical_reference is not None:
        from .prepare_physical_reference import matrix, flatten

        with np.load(physical_reference, allow_pickle=False) as archive:
            physical = {
                key: archive[key].copy()
                for key in ("c_fem", "c_diff", "log10_contrasts")
            }
        if (
            physical["c_fem"].shape != (len(samples), 6, 4)
            or physical["c_diff"].shape != (len(samples), 6, 4)
            or not np.array_equal(physical["log10_contrasts"], CONTRAST_LOG10)
        ):
            raise ValueError("Physical Micro2D reference shape/contrast order mismatch")
        implied = flatten(
            np.eye(3)
            - np.linalg.solve(matrix(physical["c_diff"]), matrix(physical["c_fem"]))
        )
        targets = np.stack([sample["C_coefs_diff"] for sample in samples])
        if not np.allclose(implied, targets, rtol=1e-5, atol=1e-7):
            raise ValueError("Physical reference does not match residual targets")
    graphs = []
    ids = []
    for row, sample in enumerate(samples):
        positions = np.asarray(sample["centroids"], dtype=np.float32) / 256
        targets = np.asarray(sample["C_coefs_diff"], dtype=np.float32)
        if targets.shape != (6, 4) or not np.isfinite(targets).all():
            raise ValueError(f"Invalid residual target in VoidSmall row {row}")
        data = graph(positions, positions, targets[0], neighbors=5, undirected=True)
        for contrast_index, (contrast, target) in enumerate(
            zip(CONTRAST_LOG10, targets, strict=True)
        ):
            graph_data = copy(data)
            graph_data.x = torch.cat(
                (
                    data.pos,
                    torch.full(
                        (len(data.pos), 1),
                        float(
                            contrast if contrast_encoding == "published" else -contrast
                        ),
                    ),
                ),
                dim=1,
            )
            graph_data.y = torch.as_tensor(target).reshape(1, 4)
            if physical is not None:
                graph_data.physical_baseline = torch.from_numpy(
                    physical["c_diff"][row, contrast_index]
                ).reshape(1, 4)
                graph_data.physical_target = torch.from_numpy(
                    physical["c_fem"][row, contrast_index]
                ).reshape(1, 4)
            graphs.append(graph_data)
            ids.append(f"{row}/log10_ratio={contrast}")
    normalization = {
        "kind": "dem_residual",
        "contrast_encoding": contrast_encoding,
        "physical_log10_contrasts": list(CONTRAST_LOG10),
        "formula": "I - inv(C_DEM) @ C_FEM",
        "components": ["C11", "C12", "C22", "C33"],
        "inverse_requires_per_graph_dem_stiffness": True,
        "physical_reference_supplied": physical is not None,
        "physical_inverse": "archived symmetric four-component residual projection",
    }
    return result(graphs, ids, ["Cij"], [4], normalization, 0.9)

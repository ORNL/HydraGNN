"""Load Gao Dataset A and prepare its historical directed 5-NN graphs."""

from pathlib import Path

import numpy as np
import torch

from ..common import graph, result


def prepare(data_root: Path) -> dict:
    import cv2

    folders = data_root / "Vf50_R4" if (data_root / "Vf50_R4").is_dir() else data_root
    ids = [f"0.5_4.0_{index}" for index in range(1, 1001)]
    raw_targets = torch.stack(
        [
            torch.as_tensor(
                torch.load(
                    folders / name / "max_f.th", map_location="cpu", weights_only=True
                )
            )
            .reshape(())
            .to(dtype=torch.float32)
            for name in ids
        ]
    )
    y_min = raw_targets.min()
    y_range = raw_targets.max() - y_min
    if not torch.isfinite(raw_targets).all() or y_range <= 0:
        raise ValueError("Invalid peak-force targets")
    targets = ((raw_targets - y_min) / y_range).numpy()
    graphs = []
    for name, target in zip(ids, targets, strict=True):
        image = torch.load(
            folders / name / "geometry.th", map_location="cpu", weights_only=True
        ).numpy()
        if image.shape != (512, 512):
            raise ValueError(f"Unexpected image shape {image.shape} for {name}")
        binary = (image.astype(np.uint8) > 0.5).astype(np.uint8)
        _, _, _, centroids = cv2.connectedComponentsWithStats(
            1 - binary, connectivity=8
        )
        positions = np.asarray(centroids[1:] / 512, dtype=np.float32)
        if len(positions) != 25:
            raise ValueError(f"Expected 25 fibers in {name}, got {len(positions)}")
        graphs.append(
            graph(
                positions,
                positions,
                target,
                neighbors=5,
                undirected=False,
                inverse_distance=True,
            )
        )
    normalization = {
        "kind": "minmax",
        "fit_scope": "all samples, historical",
        "y_min": [y_min.item()],
        "y_range": [y_range.item()],
    }
    return result(graphs, ids, ["max_f"], [1], normalization, 0.8)

"""Graph transforms and contiguous paper splits."""

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.transforms import Distance, LocalCartesian
from torch_geometric.utils import to_undirected


def graph(pos, features, target, *, neighbors, undirected, inverse_distance=False):
    pos = torch.as_tensor(np.asarray(pos), dtype=torch.float32).contiguous()
    if pos.ndim != 2 or pos.shape[1] != 2 or len(pos) < 2:
        raise ValueError(f"Expected at least two planar points, got {tuple(pos.shape)}")
    k = min(neighbors, len(pos) - 1)
    # Use the original PyG backend; tied-neighbor choices affect graph identity.
    from torch_geometric.nn import knn_graph

    edges = knn_graph(pos, k=k, loop=False)
    if undirected:
        edges = to_undirected(edges, num_nodes=len(pos))
    data = Data(
        x=torch.as_tensor(np.asarray(features), dtype=torch.float32),
        pos=pos,
        y=torch.as_tensor(np.asarray(target), dtype=torch.float32).reshape(1, -1),
        edge_index=edges,
        dataset_name=torch.tensor([0], dtype=torch.long),
    )
    data = LocalCartesian(norm=False)(Distance(norm=False)(data))
    if inverse_distance:
        if torch.any(data.edge_attr[:, 0] <= 0):
            raise ValueError("Coincident nodes make reciprocal distance undefined")
        data.edge_attr[:, 0].reciprocal_()
    return data


def result(graphs, source_ids, head_names, head_dims, normalization, fraction):
    n = len(graphs)
    train_end = int(n * fraction)
    val_end = int(n * (fraction + (1 - fraction) / 2))
    return {
        "graphs": graphs,
        "splits": {
            "train": list(range(train_end)),
            "val": list(range(train_end, val_end)),
            "test": list(range(val_end, n)),
        },
        "normalization": normalization,
        "head_names": head_names,
        "head_dims": head_dims,
        "source_ids": source_ids,
    }

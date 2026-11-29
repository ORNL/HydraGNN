"""Fatigue prediction kernels migrated from paper/fip-r2-release (342b80e9)."""

import numpy as np
import torch
from hydragnn.models import create_model_config
from kernels import state_hash
from losses import paper_loss


class _ResidualMLPNodeWrapper(torch.nn.Module):
    """Wrap an MLPNode with a learnable linear skip from input → output.

    Module-dict registration: assigning the wrapper into the parent
    `head_dict[branchtype]` slot makes torch register both the base head
    and the new skip weights as model parameters. The optimiser must be
    built AFTER wrapping or the skip weights won't be optimised — see
    `_install_residual_node_head` for the install sequence.
    """

    def __init__(self, base_head, input_dim: int, output_dim: int):
        super().__init__()
        self.base_head = base_head
        self.skip = torch.nn.Linear(input_dim, output_dim, bias=False)
        torch.nn.init.zeros_(self.skip.weight)

    def forward(self, x, batch):
        return self.base_head(x, batch) + self.skip(x)


def construct(config, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = create_model_config(config["NeuralNetwork"], use_gpu=False)
    base = model.heads_NN[0]["branch-0"]
    model.heads_NN[0]["branch-0"] = _ResidualMLPNodeWrapper(
        base, int(base.input_dim), int(base.output_dim)
    )
    model._ensure_graph_concat_projector(5, 256, torch.device("cpu"), torch.float32)
    del model.loss_function
    model.loss_function = paper_loss()
    if sum(p.numel() for p in model.parameters()) != 377974:
        raise ValueError("The published FIP architecture has 377974 parameters")
    return model

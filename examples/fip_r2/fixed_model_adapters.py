"""Isolated six-arm encoder/readout adapters; no HydraGNN source is changed."""
from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import SAGEConv, global_mean_pool

ARMS = ("G", "E", "L", "A", "P", "E0")
LOCAL_WIDTHS = (32, 127, 127)
TOTAL_PARAMETERS = 377974
NEIGHBOR_PARAMETERS = 139264


class BiasCarrier(nn.Module):
    def __init__(self, bias):
        super().__init__()
        self.bias = bias


class LocalSAGE(nn.Module):
    """Rh + V ELU(Uh) + b, with the original self matrix and single bias."""
    def __init__(self, original, width):
        super().__init__()
        self.lin_r = original.lin_r
        self.lin_l = BiasCarrier(original.lin_l.bias)
        dim_in, dim_out = original.lin_l.weight.shape[1], original.lin_l.weight.shape[0]
        self.local_u = nn.Linear(dim_in, width, bias=False)
        self.local_v = nn.Linear(width, dim_out, bias=False)
        nn.init.xavier_uniform_(self.local_u.weight)
        nn.init.xavier_uniform_(self.local_v.weight)

    def branches(self, x, edge_index=None):
        return self.lin_r(x), self.local_v(torch.nn.functional.elu(self.local_u(x)))

    def forward(self, x, edge_index, size=None):
        a, b = self.branches(x, edge_index)
        return a + b + self.lin_l.bias


class PopulationSAGE(nn.Module):
    """Original affine branches, with whole-SVE means instead of neighbors."""
    def __init__(self, original):
        super().__init__()
        self.lin_r, self.lin_l = original.lin_r, original.lin_l
        self._control_membership = None

    def branches(self, x, edge_index=None):
        membership = self._control_membership
        if membership is None:
            mean = x.mean(0, keepdim=True).expand_as(x)
        else:
            mean = global_mean_pool(x, membership)[membership]
        return self.lin_r(x), torch.nn.functional.linear(mean, self.lin_l.weight)

    def forward(self, x, edge_index, size=None):
        a, b = self.branches(x, edge_index)
        return a + b + self.lin_l.bias


def sage_modules(model):
    return [(name, layer) for name, layer in model.named_modules()
            if isinstance(layer, (SAGEConv, LocalSAGE, PopulationSAGE))]


def install(model, arm, initialization_seed):
    """Replace only the declared operations, without consuming training RNG."""
    assert arm in ARMS
    original = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    original_rng = torch.get_rng_state().clone()
    layers = sage_modules(model)
    assert len(layers) == 3 and all(isinstance(layer, SAGEConv) for _, layer in layers)
    assert [tuple(layer.lin_l.weight.shape) for _, layer in layers] == [(256, 32), (256, 256), (256, 256)]
    if arm in ("L", "P"):
        with torch.random.fork_rng(devices=[]):
            # Independent, fixed stream for genuinely additional local matrices.
            private = torch.Generator(device="cpu").manual_seed(2026112400 + int(initialization_seed))
            torch.set_rng_state(private.get_state())
            for (name, old), width in zip(layers, LOCAL_WIDTHS):
                parent, _, key = name.rpartition(".")
                setattr(model.get_submodule(parent), key, LocalSAGE(old, width))
    elif arm == "A":
        for name, old in layers:
            parent, _, key = name.rpartition(".")
            setattr(model.get_submodule(parent), key, PopulationSAGE(old))
    assert torch.equal(torch.get_rng_state(), original_rng)

    def input_control(_model, args):
        data = args[0]
        if arm in ("E", "E0"):
            data = data.clone()
            data.edge_index = data.edge_index[:, :0]
            if getattr(data, "edge_attr", None) is not None:
                data.edge_attr = data.edge_attr[:0]
            if arm == "E0":
                data.x[:, 19] = 0
        if arm == "A":
            membership = getattr(data, "batch", None)
            for _, layer in sage_modules(_model):
                layer._control_membership = membership
        return (data,) + args[1:]

    model.register_forward_pre_hook(input_control)
    if arm == "P":
        model.graph_pooling = "mean"
        model.graph_pool_reduction = "mean"
        model.graph_pool_fn = global_mean_pool
        # The original closure reads the two attributes above at call time.
    assert sum(parameter.numel() for parameter in model.parameters()) == TOTAL_PARAMETERS
    state = model.state_dict()
    common = [name for name in original if name in state and state[name].shape == original[name].shape]
    assert all(torch.equal(state[name].cpu(), original[name]) for name in common)
    if arm in ("G", "E", "A", "E0"):
        assert set(state) == set(original) and len(common) == len(original)
    else:
        removed = set(original) - set(state)
        assert len(removed) == 3 and all(name.endswith("lin_l.weight") for name in removed)
        assert sum(original[name].numel() for name in removed) == NEIGHBOR_PARAMETERS
        added = set(state) - set(original)
        assert len(added) == 6 and sum(state[name].numel() for name in added) == NEIGHBOR_PARAMETERS
    model._control_arm = arm
    return dict(arm=arm, parameters=TOTAL_PARAMETERS, common_tensors_bitwise_equal=len(common),
                original_rng_preserved=True, final_pooling=model.graph_pooling)


def branch_rms(model, batch):
    """Measure the actual pre-bias self/second branch on one fixed batch."""
    values, handles = [], []
    for name, layer in sage_modules(model):
        def capture(module, args, kwargs, name=name):
            x = args[0] if args else kwargs["x"]
            edges = args[1] if len(args) > 1 else kwargs["edge_index"]
            if isinstance(module, (LocalSAGE, PopulationSAGE)):
                self_branch, other = module.branches(x, edges)
            else:
                mean = module.propagate(edges, x=(x, x), size=None)
                self_branch = module.lin_r(x)
                other = torch.nn.functional.linear(mean, module.lin_l.weight)
            values.append(dict(layer=name, self_rms=float(self_branch.square().mean().sqrt()),
                               second_rms=float(other.square().mean().sqrt()),
                               bias_rms=float(module.lin_l.bias.square().mean().sqrt())))
        handles.append(layer.register_forward_pre_hook(capture, with_kwargs=True))
    mode = model.training
    try:
        model.eval()
        with torch.no_grad():
            model(batch)
    finally:
        for handle in handles:
            handle.remove()
        model.train(mode)
    assert len(values) == 3
    return values

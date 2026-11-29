##############################################################################
# Copyright (c) 2026, Oak Ridge National Laboratory                          #
# All rights reserved.                                                       #
#                                                                            #
# This file is part of HydraGNN and is distributed under a BSD 3-clause      #
# license. For the licensing terms see the LICENSE file in the top-level     #
# directory.                                                                 #
#                                                                            #
# SPDX-License-Identifier: BSD-3-Clause                                      #
##############################################################################

import os
import numpy as np

import torch
import torch.distributed as dist
from torch_geometric.utils import degree
from hydragnn.utils.print.print_utils import print_master, iterate_tqdm

from hydragnn.distributed import (
    get_comm_size_and_rank,
    get_device,
    get_device_name,
)
from collections import OrderedDict
from torch.distributed.optim import ZeroRedundancyOptimizer


def activation_function_selection(activation_function_string: str):
    if activation_function_string == "relu":
        return torch.nn.ReLU()
    elif activation_function_string == "silu":
        return torch.nn.SiLU()
    elif activation_function_string == "selu":
        return torch.nn.SELU()
    elif activation_function_string == "prelu":
        return torch.nn.PReLU()
    elif activation_function_string == "elu":
        return torch.nn.ELU()
    elif activation_function_string == "lrelu_001":
        return torch.nn.LeakyReLU(0.01)
    elif activation_function_string == "lrelu_01":
        return torch.nn.LeakyReLU(0.1)
    elif activation_function_string == "lrelu_025":
        return torch.nn.LeakyReLU(0.25)
    elif activation_function_string == "lrelu_05":
        return torch.nn.LeakyReLU(0.5)
    elif activation_function_string == "sigmoid":
        return torch.nn.Sigmoid()
    elif activation_function_string == "tanh":
        return torch.nn.Tanh()


def loss_function_selection(loss_function_string: str):
    if loss_function_string == "mse":
        return torch.nn.functional.mse_loss
    elif loss_function_string == "mae":
        return torch.nn.functional.l1_loss
    elif loss_function_string == "huber":
        return torch.nn.HuberLoss(delta=1.0)
    elif loss_function_string == "smooth_l1":
        return torch.nn.SmoothL1Loss()
    elif loss_function_string == "rmse":
        return lambda x, y: torch.sqrt(torch.nn.functional.mse_loss(x, y))
    elif loss_function_string == "GaussianNLLLoss":
        return torch.nn.GaussianNLLLoss()
    elif loss_function_string == "binary_cross_entropy":
        return torch.nn.functional.binary_cross_entropy_with_logits
    else:
        ImportError


def multitask_optim_state_dict(model, optimizer):
    """Custom optimizer state dict for MultiTaskModelMP with FSDP"""

    from hydragnn.models import MultiTaskModelMP, DualOptimizer

    assert isinstance(model, MultiTaskModelMP)
    assert isinstance(optimizer, DualOptimizer)

    ## Need a patch to fix dist.broadcast_object_list
    import torch.distributed as dist

    _orig = dist.broadcast_object_list

    ## pytorch is not handling correctly with a custom group
    def _patch_broadcast_object_list(obj_list, src=0, group=None, device=None):
        # e.g., add debug logging
        # print(f"[rank {dist.get_rank()}] broadcasting from {src}")
        return _orig(obj_list, group_src=src, group=group, device=device)

    dist.broadcast_object_list = _patch_broadcast_object_list

    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    optimizer_state_dict1 = FSDP.full_optim_state_dict(
        model.encoder, optimizer.optimizer1, rank0_only=False, group=model.shared_pg
    )
    optimizer_state_dict2 = FSDP.full_optim_state_dict(
        model.decoder, optimizer.optimizer2, rank0_only=False, group=model.head_pg
    )
    optimizer_state_dict = {
        "optimizer1": optimizer_state_dict1,
        "optimizer2": optimizer_state_dict2,
    }

    ## rollback
    dist.broadcast_object_list = _orig

    return optimizer_state_dict


def checkpoint_metadata(config, train_loader=None):
    """Extra checkpoint entries: resolved config, schema version, normalizer."""
    import json

    from hydragnn.config.variable_schema import SCHEMA_VERSION

    normalizer = getattr(getattr(train_loader, "dataset", None), "normalizer", None)
    return {
        # Stored as JSON text so torch.load(weights_only=True) can read it.
        "config": json.dumps(
            config, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)
        ),
        "schema_version": SCHEMA_VERSION,
        "normalizer": None if normalizer is None else normalizer.state_dict(),
    }


def _checkpoint_file(model, model_name, path):
    from hydragnn.models import MultiTaskModelMP

    fname = model_name
    if isinstance(model, MultiTaskModelMP):
        fname += f"_branch{model.branch_id}"
    return os.path.join(path, model_name, fname + ".pk")


def load_checkpoint_metadata(model_name, path="./logs/", model=None):
    """Return (config, schema_version, normalizer) from a checkpoint.

    Pass ``model`` so multi-branch checkpoints resolve to this rank's
    ``<name>_branch<id>.pk`` file, as in ``load_existing_model``. Checkpoints
    written before these entries existed yield ``None`` values.
    """
    path_name = _checkpoint_file(model, model_name, path)
    return _parse_metadata(torch.load(path_name, map_location="cpu", weights_only=True))


def _parse_metadata(checkpoint):
    import json

    from hydragnn.preprocess.field_normalizer import FieldNormalizer

    config = checkpoint.get("config")
    state = checkpoint.get("normalizer")
    return (
        None if config is None else json.loads(config),
        checkpoint.get("schema_version"),
        None if state is None else FieldNormalizer.from_state_dict(state),
    )


def checkpoint_mismatches(
    config, saved_config, saved_version, saved_normalizer, normalizer=None
):
    """List human-readable differences between a run and a checkpoint's metadata."""
    import json

    from hydragnn.config.variable_schema import SCHEMA_VERSION

    if saved_config is None:
        return []
    current = json.loads(checkpoint_metadata(config)["config"])
    problems = []
    if saved_version != SCHEMA_VERSION:
        problems.append(
            f"schema_version: checkpoint {saved_version}, current {SCHEMA_VERSION}"
        )
    for section, getter in (
        ("Variables", lambda c: c.get("Variables")),
        (
            "NeuralNetwork.Architecture",
            lambda c: c.get("NeuralNetwork", {}).get("Architecture"),
        ),
    ):
        old, new = getter(saved_config), getter(current)
        if old == new:
            continue
        if isinstance(old, dict) and isinstance(new, dict):
            keys = sorted(
                k for k in old.keys() | new.keys() if old.get(k) != new.get(k)
            )
            for k in keys:
                problems.append(
                    f"{section}.{k}: checkpoint {old.get(k)!r}, current {new.get(k)!r}"
                )
        else:
            problems.append(f"{section}: checkpoint {old!r}, current {new!r}")
    if (normalizer is None) != (saved_normalizer is None):
        problems.append(
            "normalizer: checkpoint "
            + ("has none" if saved_normalizer is None else "has one")
            + ", current run "
            + ("has none" if normalizer is None else "has one")
        )
    elif (
        normalizer is not None
        and normalizer.state_dict() != saved_normalizer.state_dict()
    ):
        problems.append(
            "normalizer: statistics differ from the checkpoint; "
            "the checkpoint's statistics should be used"
        )
    return problems


def load_and_validate(
    model,
    model_name,
    config,
    path="./logs/",
    optimizer=None,
    normalizer=None,
    strict=False,
    use_deepspeed=False,
):
    """Check a checkpoint's metadata against ``config``, then load its weights.

    Mismatches warn, or raise ``ValueError`` when ``strict``. Returns the
    checkpoint's normalizer (``None`` for old checkpoints) so inference can
    reuse the training statistics.
    """
    import warnings

    if use_deepspeed:
        # DeepSpeed keeps metadata in client_state, readable only by loading,
        # so validation happens after the weights are restored.
        _, client_state = model.load_checkpoint(
            os.path.join(path, model_name), model_name
        )
        saved_config, saved_version, saved_normalizer = _parse_metadata(
            client_state or {}
        )
    else:
        saved_config, saved_version, saved_normalizer = load_checkpoint_metadata(
            model_name, path, model
        )
    if saved_config is None:
        print_master(f"Checkpoint {model_name} has no metadata; not validated")
    problems = checkpoint_mismatches(
        config, saved_config, saved_version, saved_normalizer, normalizer
    )
    if problems:
        message = (
            f"Checkpoint {model_name} does not match the current run:\n  "
            + "\n  ".join(problems)
        )
        if strict:
            raise ValueError(message)
        warnings.warn(message)
    if not use_deepspeed:
        load_existing_model(model, model_name, path, optimizer)
    return saved_normalizer


def save_model(
    model, optimizer, name, path="./logs/", use_deepspeed=False, metadata=None
):
    """Save both model and optimizer state in a single checkpoint file"""
    if not use_deepspeed:
        _, world_rank = get_comm_size_and_rank()
        if hasattr(optimizer, "consolidate_state_dict"):
            optimizer.consolidate_state_dict()

        from hydragnn.models import MultiTaskModelMP

        use_multitask = isinstance(model, MultiTaskModelMP)
        if use_multitask:
            eligible = model.head_pg_rank == 0
        else:
            eligible = world_rank == 0

        use_fsdp = bool(int(os.getenv("HYDRAGNN_USE_FSDP", "0")))
        fsdp_version = int(os.getenv("HYDRAGNN_FSDP_VERSION", "1"))
        if use_fsdp and fsdp_version == 1:
            from torch.distributed.fsdp import (
                FullyShardedDataParallel as FSDP,
                StateDictType,
                FullStateDictConfig,
                FullOptimStateDictConfig,
            )

            if use_multitask:
                model_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=False)
                optim_cfg = FullOptimStateDictConfig(
                    offload_to_cpu=True, rank0_only=False
                )
            else:
                model_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
                optim_cfg = FullOptimStateDictConfig(
                    offload_to_cpu=True, rank0_only=True
                )

            with FSDP.state_dict_type(
                model, StateDictType.FULL_STATE_DICT, model_cfg, optim_cfg
            ):
                model_state_dict = model.state_dict()
                optimizer_state_dict = (
                    multitask_optim_state_dict(model, optimizer)
                    if use_multitask
                    else optimizer.state_dict()
                )
        else:
            model_state_dict = model.state_dict()
            if isinstance(optimizer, ZeroRedundancyOptimizer):
                if world_rank == 0:
                    ## Only rank 0 have the full optimizer state for ZeroRedundancyOptimizer
                    optimizer_state_dict = optimizer.state_dict()
                else:
                    optimizer_state_dict = None
            else:
                optimizer_state_dict = optimizer.state_dict()

        if eligible:
            epoch = os.getenv("HYDRAGNN_EPOCH", None)  ## str or None
            if epoch is not None:
                fname = f"{name}_epoch_{epoch}"
            else:
                fname = f"{name}"

            if use_multitask:
                fname = fname + f"_branch{model.branch_id}"

            fname = fname + ".pk"
            path_name = os.path.join(path, name, fname)
            torch.save(
                {
                    "model_state_dict": model_state_dict,
                    "optimizer_state_dict": optimizer_state_dict,
                    **(metadata or {}),
                },
                path_name,
            )
            if epoch is not None:
                link = os.path.join(path, name, f"{name}.pk")
                if use_multitask:
                    link = os.path.join(
                        path, name, f"{name}_branch{model.branch_id}.pk"
                    )
                if os.path.lexists(link):
                    os.remove(link)
                os.symlink(fname, link)
        dist.barrier()
    else:
        model.save_checkpoint(
            os.path.join(path, name), name, client_state=dict(metadata or {})
        )


def get_summary_writer(name, path="./logs/"):
    _, world_rank = get_comm_size_and_rank()
    writer = None
    if world_rank == 0:
        from torch.utils.tensorboard import SummaryWriter

        path_name = os.path.join(path, name)
        writer = SummaryWriter(path_name)
    return writer


def load_existing_model_config(
    model, config, path="./logs/", optimizer=None, use_deepspeed=False
):
    if "continue" in config and config["continue"]:
        model_name = config["startfrom"]
        load_existing_model(
            model, model_name, path, optimizer, use_deepspeed=use_deepspeed
        )


def load_existing_model(
    model, model_name, path="./logs/", optimizer=None, use_deepspeed=False
):
    """Load both model and optimizer state from a single checkpoint file"""
    if not use_deepspeed:
        from hydragnn.models import MultiTaskModelMP

        use_multitask = isinstance(model, MultiTaskModelMP)
        fname = (
            model_name + f"_branch{model.branch_id}" if use_multitask else model_name
        )
        path_name = os.path.join(path, model_name, fname + ".pk")

        map_location = {"cuda:%d" % 0: get_device_name()}
        print_master("Load existing model:", path_name)
        checkpoint = torch.load(path_name, map_location=map_location)
        state_dict = checkpoint["model_state_dict"]
        ## To be compatible with old checkpoint which was not written as a ddp model
        if next(iter(model.state_dict())).startswith("module") and not next(
            iter(state_dict)
        ).startswith("module"):
            ddp_state_dict = OrderedDict()
            for k, v in state_dict.items():
                k = "module." + k
                ddp_state_dict[k] = v
            state_dict = ddp_state_dict
        # Ensure optional graph conditioner modules exist before strict load.
        target_model = model.module if hasattr(model, "module") else model
        graph_cond_key = None
        concat_cond_key = None
        pool_cond_key = None
        for key in state_dict.keys():
            if key.endswith("graph_conditioner.0.weight"):
                graph_cond_key = key
            if key.endswith("graph_concat_projector.weight") or key.endswith(
                "graph_concat_projector.0.weight"
            ):
                concat_cond_key = key
            if key.endswith("graph_pool_projector.0.weight"):
                pool_cond_key = key
        supports_pool_conditioning = "graph" in getattr(
            target_model, "head_type", ()
        ) and getattr(target_model, "supports_graph_pool_conditioning", True)
        if pool_cond_key and not supports_pool_conditioning:
            raise ValueError(
                "Checkpoint contains pooled graph-conditioning parameters, but the "
                f"{target_model.__class__.__name__} output path has no supported graph head"
            )
        if graph_cond_key and hasattr(target_model, "_ensure_graph_conditioner"):
            if getattr(target_model, "graph_conditioner", None) is None:
                graph_attr_dim = state_dict[graph_cond_key].shape[1]
                # Toggle conditioning on to align with checkpoint contents.
                target_model.use_graph_attr_conditioning = True
                target_model._ensure_graph_conditioner(
                    graph_attr_dim, target_model.device
                )
        if concat_cond_key and hasattr(target_model, "_ensure_graph_concat_projector"):
            if getattr(target_model, "graph_concat_projector", None) is None:
                in_features = state_dict[concat_cond_key].shape[1]
                channel_dim = getattr(target_model, "hidden_dim", in_features)
                graph_attr_dim = max(in_features - channel_dim, 1)
                target_model.use_graph_attr_conditioning = True
                target_model.graph_attr_conditioning_mode = "concat_node"
                target_model._ensure_graph_concat_projector(
                    graph_attr_dim=graph_attr_dim,
                    channel_dim=channel_dim,
                    device=target_model.device,
                )
        if pool_cond_key and hasattr(target_model, "_ensure_graph_pool_projector"):
            if getattr(target_model, "graph_pool_projector", None) is None:
                in_features = state_dict[pool_cond_key].shape[1]
                channel_dim = getattr(target_model, "hidden_dim", in_features)
                graph_attr_dim = max(in_features - channel_dim, 1)
                target_model.use_graph_attr_conditioning = True
                target_model.graph_attr_conditioning_mode = "fuse_pool"
                target_model._ensure_graph_pool_projector(
                    graph_attr_dim=graph_attr_dim,
                    channel_dim=channel_dim,
                    device=target_model.device,
                )

        # Ensure per-edge-type projectors (e.g. HeteroHEATStack.edge_lin_dict)
        # exist before strict load: they are created lazily on first forward
        # pass, so a freshly constructed model won't have these keys yet.
        if hasattr(target_model, "_ensure_edge_projector"):
            edge_lin_marker = "edge_lin_dict."
            for key, tensor in state_dict.items():
                if edge_lin_marker not in key or not key.endswith(".weight"):
                    continue
                edge_type_key = key.split(edge_lin_marker, 1)[1][: -len(".weight")]
                existing = getattr(target_model, "edge_lin_dict", None)
                if existing is not None and edge_type_key in existing:
                    continue
                edge_attr_dim = tensor.shape[1]
                target_model._ensure_edge_projector(
                    edge_type_key, edge_attr_dim, target_model.device
                )

        ## Load with FSDP
        use_fsdp = bool(int(os.getenv("HYDRAGNN_USE_FSDP", "0")))
        fsdp_version = int(os.getenv("HYDRAGNN_FSDP_VERSION", "1"))
        if use_fsdp and fsdp_version == 1:
            from torch.distributed.fsdp import (
                FullyShardedDataParallel as FSDP,
                StateDictType,
            )

            with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT):
                model.load_state_dict(state_dict)
                if (optimizer is not None) and ("optimizer_state_dict" in checkpoint):
                    if use_multitask:
                        ## MultiTaskModelMP uses standard optimizer
                        optimizer_state_dict = checkpoint["optimizer_state_dict"]

                    else:
                        optimizer_state_dict = FSDP.optim_state_dict_to_load(
                            model, optimizer, checkpoint["optimizer_state_dict"]
                        )
                    optimizer.load_state_dict(optimizer_state_dict)
        else:
            model.load_state_dict(state_dict)
            if (optimizer is not None) and ("optimizer_state_dict" in checkpoint):
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    else:
        model.load_checkpoint(os.path.join(path, model_name), model_name)


def update_multibranch_heads(output_heads):
    """
    #convert the config for hydragnn heads from old to new ones with multibranch
     "output_heads": {
                "graph": [
                    {
                        "type": "branch-0",
                        "architecture": {
                            "num_sharedlayers": 2,
                            "dim_sharedlayers": 50,
                            "num_headlayers": 1,
                            "dim_headlayers": [889]
                        }
                    }
                ],
            },
    """
    output_heads_updated = output_heads.copy()
    for name, val in output_heads.items():
        if isinstance(val, list):
            for branch in val:
                if not (
                    isinstance(branch, dict)
                    and "type" in branch
                    and "architecture" in branch
                ):
                    raise ValueError(
                        f"output_heads['{name}'] does not contain proper branch config, {val}."
                    )
        elif isinstance(val, dict):
            # Legacy case ➜ wrap & inject branch label
            output_heads_updated[name] = [{"type": "branch-0", "architecture": val}]
        else:
            raise ValueError("Unknown output_heads config!")

    return output_heads_updated


## These functions may cause OOM if dataset is too large
## to fit in a single GPU (i.e., with DDP). Use with caution.
## Recommend to use calculate_PNA_degree_dist or calculate_avg_deg_dist
def calculate_PNA_degree(loader, max_neighbours):
    backend = os.getenv("HYDRAGNN_AGGR_BACKEND", "torch")
    if backend == "torch":
        return calculate_PNA_degree_dist(loader, max_neighbours)
    elif backend == "mpi":
        return calculate_PNA_degree_mpi(loader, max_neighbours)
    else:
        deg = torch.zeros(max_neighbours + 1, dtype=torch.long)
        for data in iterate_tqdm(loader, 2, desc="Calculate PNA degree"):
            d = degree(data.edge_index[1], num_nodes=data.num_nodes, dtype=torch.long)
            deg += torch.bincount(d, minlength=deg.numel())[: max_neighbours + 1]
        return deg


def calculate_avg_deg(loader):
    backend = os.getenv("HYDRAGNN_AGGR_BACKEND", "torch")
    if backend == "torch":
        return calculate_avg_deg_dist(loader)
    elif backend == "mpi":
        return calculate_avg_deg_mpi(loader)
    else:
        deg = torch.zeros(1, dtype=torch.long)
        counter = torch.zeros(1, dtype=torch.long)
        for data in iterate_tqdm(loader, 2, desc="Calculate avg degree"):
            d = degree(data.edge_index[1], num_nodes=data.num_nodes, dtype=torch.long)
            deg += d.sum()
            counter += d.size(0)
        return deg / counter


def calculate_PNA_degree_dist(loader, max_neighbours):
    assert dist.is_initialized()
    deg = torch.zeros(max_neighbours + 1, dtype=torch.long)
    for data in iterate_tqdm(loader, 2, desc="Calculate PNA degree"):
        d = degree(data.edge_index[1], num_nodes=data.num_nodes, dtype=torch.long)
        deg += torch.bincount(d, minlength=deg.numel())[: max_neighbours + 1]
    deg = deg.to(get_device())
    dist.all_reduce(deg, op=dist.ReduceOp.SUM)
    deg = deg.detach().cpu()
    return deg


def calculate_avg_deg_dist(loader):
    assert dist.is_initialized()
    deg = torch.zeros(1, dtype=torch.long)
    counter = torch.zeros(1, dtype=torch.long)
    for data in iterate_tqdm(loader, 2, desc="Calculate avg degree"):
        d = degree(data.edge_index[1], num_nodes=data.num_nodes, dtype=torch.long)
        deg += d.sum()
        counter += d.size(0)
    deg = deg.to(get_device())
    counter = counter.to(get_device())
    dist.all_reduce(deg, op=dist.ReduceOp.SUM)
    dist.all_reduce(counter, op=dist.ReduceOp.SUM)
    deg = deg.detach().cpu()
    counter = counter.detach().cpu()
    return deg / counter


def calculate_PNA_degree_mpi(loader, max_neighbours):
    assert dist.is_initialized()
    deg = torch.zeros(max_neighbours + 1, dtype=torch.long)
    for data in iterate_tqdm(loader, 2, desc="Calculate PNA degree"):
        d = degree(data.edge_index[1], num_nodes=data.num_nodes, dtype=torch.long)
        deg += torch.bincount(d, minlength=deg.numel())[: max_neighbours + 1]
    from mpi4py import MPI

    deg = MPI.COMM_WORLD.allreduce(deg.numpy(), op=MPI.SUM)
    return torch.tensor(deg)


def calculate_avg_deg_mpi(loader):
    assert dist.is_initialized()
    deg = torch.zeros(1, dtype=torch.long)
    counter = torch.zeros(1, dtype=torch.long)
    for data in iterate_tqdm(loader, 2, desc="Calculate avg degree"):
        d = degree(data.edge_index[1], num_nodes=data.num_nodes, dtype=torch.long)
        deg += d.sum()
        counter += d.size(0)
    from mpi4py import MPI

    deg = MPI.COMM_WORLD.allreduce(deg.numpy(), op=MPI.SUM)
    counter = MPI.COMM_WORLD.allreduce(counter.numpy(), op=MPI.SUM)
    return deg / counter


def unsorted_segment_mean(data, segment_ids, num_segments):
    result_shape = (num_segments, data.size(1))
    segment_ids = segment_ids.unsqueeze(-1).expand(-1, data.size(1))
    result = data.new_full(result_shape, 0)  # Init empty result tensor.
    count = data.new_full(result_shape, 0)
    result.scatter_add_(0, segment_ids, data)
    count.scatter_add_(0, segment_ids, torch.ones_like(data))
    return result / count.clamp(min=1)


def print_model(model):
    """print model's parameter size layer by layer"""
    num_params = 0
    num_bytes = 0
    for k, v in model.state_dict().items():
        print_master("%50s\t%20s\t%10d" % (k, list(v.shape), v.numel()))
        num_params += v.numel()
        num_bytes += v.numel() * v.element_size()
    print_master("-" * 50)
    print_master("%50s\t%20s\t%10d" % ("Total", "", num_params))
    print_master("All (total, MB): %d %g" % (num_params, num_bytes / 1024 / 1024))


def print_optimizer(optimizer):
    """print optimizer state size tensor by tensor"""
    num_elems = 0
    num_bytes = 0

    for param_id, state in optimizer.state.items():
        for name, v in state.items():
            if not torch.is_tensor(v):
                continue
            elems = v.numel()
            bytes_ = elems * v.element_size()
            print_master("%50s\t%20s\t%10d" % (name, list(v.shape), elems))
            num_elems += elems
            num_bytes += bytes_

    print("-" * 50)
    print("%50s\t%20s\t%10d" % ("Total optimizer state", "", num_elems))
    print(
        "All optimizer state (total, MB): %d %g" % (num_elems, num_bytes / 1024 / 1024)
    )


def print_optimizer(optimizer):
    """print optimizer state size tensor by tensor"""
    num_elems = 0
    num_bytes = 0

    for param_id, state in optimizer.state.items():
        for name, v in state.items():
            if not torch.is_tensor(v):
                continue
            elems = v.numel()
            bytes_ = elems * v.element_size()
            print_master("%50s\t%20s\t%10d" % (name, list(v.shape), elems))
            num_elems += elems
            num_bytes += bytes_

    print("-" * 50)
    print("%50s\t%20s\t%10d" % ("Total optimizer state", "", num_elems))
    print(
        "All optimizer state (total, MB): %d %g" % (num_elems, num_bytes / 1024 / 1024)
    )


def tensor_divide(x1, x2):
    return torch.from_numpy(np.divide(x1, x2, out=np.zeros_like(x1), where=x2 != 0))


# early stop based on validation loss
class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.val_loss_min = float("inf")
        self.count = 0

    def __call__(self, val_loss):
        if val_loss > self.val_loss_min + self.min_delta:
            self.count += 1
            if self.count >= self.patience:
                return True
        else:
            self.val_loss_min = val_loss
            self.count = 0
        return False


class Checkpoint:
    """
    Checkpoints the model and optimizer when:
        + The performance metric is smaller than the stored performance metric
    Args
      warmup: (int) Number of epochs to warmup prior to checkpointing.
      path: (str) Path for checkpointing
      name: (str) Model name for the directory and the file to save.
    """

    def __init__(
        self,
        name: str,
        warmup: int = 0,
        path: str = "./logs/",
        use_deepspeed: bool = False,
        metadata=None,
    ):
        self.metadata = metadata
        self.count = 1
        self.warmup = warmup
        self.path = path
        self.name = name
        self.min_perf_metric = float("inf")
        self.min_delta = 0
        self.use_deepspeed = use_deepspeed

    def __call__(self, model, optimizer, perf_metric):
        if (perf_metric > self.min_perf_metric + self.min_delta) or (
            self.count < self.warmup
        ):
            self.count += 1
            return False
        else:
            self.min_perf_metric = perf_metric
            save_model(
                model,
                optimizer,
                name=self.name,
                path=self.path,
                use_deepspeed=self.use_deepspeed,
                metadata=self.metadata,
            )
            return True

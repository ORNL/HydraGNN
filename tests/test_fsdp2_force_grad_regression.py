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
import tempfile
from importlib import import_module

import pytest
import torch
import torch.distributed as dist
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from hydragnn.domain_losses import InteratomicPotentialDomainLoss
from hydragnn.models.create import create_model
from hydragnn.distributed import get_distributed_model
from hydragnn.models.utils.model import update_multibranch_heads

loops = import_module("hydragnn.train.loops")


pytestmark = pytest.mark.mpi_skip()


def _build_tiny_interatomic_batch(num_nodes=4):
    pos = torch.randn(num_nodes, 3, dtype=torch.float32)
    x = torch.randint(1, 5, (num_nodes, 1), dtype=torch.int64).float()
    batch = torch.zeros(num_nodes, dtype=torch.long)
    energy = torch.randn(1, 1, dtype=torch.float32)
    forces = torch.randn(num_nodes, 3, dtype=torch.float32)
    pe = torch.randn(num_nodes, 6, dtype=torch.float32)

    edge_index = []
    for i in range(num_nodes):
        for j in range(num_nodes):
            if i != j:
                edge_index.append([i, j])
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()

    return Data(
        x=x,
        pos=pos,
        edge_index=edge_index,
        batch=batch,
        energy=energy,
        forces=forces,
        pe=pe,
        edge_shifts=torch.zeros(edge_index.size(1), 3, dtype=torch.float32),
    )


def _bf16_supported():
    if torch.cuda.is_available():
        return torch.cuda.get_device_properties(0).major >= 7
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return True
    return bool(getattr(torch.backends.cpu, "has_bf16", False))


@pytest.mark.gpu()
@pytest.mark.parametrize("precision", ["fp32", "fp64", "bf16"])
@pytest.mark.parametrize(
    "mpnn_type",
    ["EGNN", "DimeNet", "SchNet", "MACE", "PAINN", "PNAEq"],
)
def test_fsdp2_enhanced_wrapper_force_grad_regression(
    monkeypatch, precision, mpnn_type
):
    has_cuda = torch.cuda.is_available()
    has_xpu = hasattr(torch, "xpu") and torch.xpu.is_available()
    if not (has_cuda or has_xpu):
        pytest.skip("FSDP2 force-grad regression requires CUDA or XPU")
    if precision == "bf16" and not _bf16_supported():
        pytest.skip("bf16 precision is not supported on this device")

    backend = "gloo"
    if dist.is_initialized():
        pytest.skip("Distributed process group already initialized")

    # The fixture has four fully connected nodes with three incoming edges each.
    model_options = {
        "EGNN": {},
        "DimeNet": dict(
            basis_emb_size=4,
            envelope_exponent=5,
            int_emb_size=4,
            out_emb_size=8,
            num_after_skip=1,
            num_before_skip=1,
            num_radial=4,
            num_spherical=2,
            radius=3.0,
        ),
        "SchNet": dict(num_gaussians=4, num_filters=4, max_neighbours=8, radius=3.0),
        "MACE": dict(
            radius=3.0,
            radial_type="bessel",
            num_radial=3,
            max_ell=1,
            node_max_ell=1,
            avg_num_neighbors=3.0,
            envelope_exponent=5,
            correlation=2,
        ),
        "PAINN": dict(num_radial=4, radius=3.0),
        "PNAEq": dict(pna_deg=[0, 0, 0, 4], num_radial=4, radius=3.0),
    }

    with tempfile.NamedTemporaryFile() as init_file:
        dist.init_process_group(
            backend=backend,
            init_method=f"file://{init_file.name}",
            rank=0,
            world_size=1,
        )

        try:
            monkeypatch.setenv("HYDRAGNN_USE_FSDP", "1")
            monkeypatch.setenv("HYDRAGNN_FSDP_VERSION", "2")
            monkeypatch.setenv("HYDRAGNN_FSDP_STRATEGY", "SHARD_GRAD_OP")
            monkeypatch.setenv("HYDRAGNN_AGGR_BACKEND", "torch")
            monkeypatch.setenv("HYDRAGNN_USE_ddstore", "0")

            output_heads = {
                "node": {
                    "num_sharedlayers": 1,
                    "dim_sharedlayers": 16,
                    "num_headlayers": 1,
                    "dim_headlayers": [1],
                    "type": "mlp",
                }
            }

            model = create_model(
                mpnn_type=mpnn_type,
                input_dim=1,
                hidden_dim=32,
                output_dim=[1],
                pe_dim=6,
                global_attn_engine="",
                global_attn_type="",
                global_attn_heads=1,
                output_type=["node"],
                output_heads=update_multibranch_heads(output_heads),
                activation_function="relu",
                loss_function_type="mse",
                task_weights=[1.0],
                num_conv_layers=2,
                num_nodes=16,
                domain_loss_config={
                    "enabled": True,
                    "provider": "interatomic_potential",
                    "supervised": {
                        "default_metric": "mse",
                        "terms": [
                            {
                                "variable": "energy",
                                "weight": 1.0,
                                "normalization": "per_structure",
                            },
                            {
                                "variable": "energy_per_atom",
                                "weight": 1.0,
                                "normalization": "per_atom",
                            },
                            {
                                "variable": "forces",
                                "weight": 1.0,
                                "prediction": {
                                    "operator": "negative_gradient",
                                    "of": "energy",
                                    "with_respect_to": "positions",
                                },
                            },
                        ],
                    },
                    "constraints": [],
                    "constraint_optimizer": {"type": "fixed_penalty"},
                },
                use_gpu=True,
                **model_options[mpnn_type],
            )

            assert isinstance(model, InteratomicPotentialDomainLoss)

            with pytest.warns(
                RuntimeWarning,
                match=(
                    r"^Using HYDRAGNN_FSDP_STRATEGY=SHARD_GRAD_OP with FSDP v2 maps to "
                    r"reshard_after_forward=False for approximate behavior\.$"
                ),
            ):
                model = get_distributed_model(model, verbosity=0)

            _, param_dtype, _ = loops.resolve_precision(precision)
            model = model.to(dtype=param_dtype)

            reshard_calls = []
            original_setter = loops.set_reshard_after_backward

            def _spy_setter(model_obj, enabled):
                reshard_calls.append(enabled)
                return original_setter(model_obj, enabled)

            monkeypatch.setattr(loops, "set_reshard_after_backward", _spy_setter)
            monkeypatch.setattr(
                loops, "print_peak_memory", lambda *args, **kwargs: None
            )

            data = _build_tiny_interatomic_batch()
            loader = DataLoader([data], batch_size=1, shuffle=False)
            optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)

            train_error, task_errors = loops.train(
                loader,
                model,
                optimizer,
                verbosity=0,
                num_tasks=3,
                compute_grad_energy=True,
                precision=precision,
            )
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()

    assert torch.isfinite(train_error)
    assert len(task_errors) == 3
    assert torch.isfinite(task_errors).all()
    assert reshard_calls, "Expected FSDP2 reshard toggling calls"
    assert reshard_calls[0] is False
    assert True in reshard_calls

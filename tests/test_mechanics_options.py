"""Compatibility contracts for paper-required optional factory settings."""

import pytest
import torch
from torch_geometric.data import Batch, Data

from hydragnn.models import create_model, create_model_config
from hydragnn.models.utils import (
    activation_function_selection,
    loss_function_selection,
    update_multibranch_heads,
)

pytestmark = pytest.mark.mpi_skip()


def args():
    return dict(
        mpnn_type="SAGE",
        input_dim=2,
        hidden_dim=8,
        output_dim=[1],
        pe_dim=0,
        global_attn_engine="",
        global_attn_type="",
        global_attn_heads=1,
        output_type=["graph"],
        output_heads=update_multibranch_heads(
            {
                "graph": {
                    "num_sharedlayers": 1,
                    "dim_sharedlayers": 4,
                    "num_headlayers": 1,
                    "dim_headlayers": [4],
                }
            }
        ),
        activation_function="elu",
        loss_function_type="mse",
        task_weights=[1.0],
        num_conv_layers=2,
        use_gpu=False,
    )


def graph():
    return Batch.from_data_list(
        [
            Data(
                x=torch.ones(5, 2),
                pos=torch.zeros(5, 2),
                edge_index=torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 0]]),
                dataset_name=torch.tensor([0]),
            )
        ]
    )


def test_sage_default_preserves_state_and_attention_dropout():
    default = create_model(**args())
    explicit = create_model(**args(), sage_conv_dropout=0.0, initialization_seed=0)
    assert default.global_attn_dropout == explicit.global_attn_dropout == 0.25
    assert default.state_dict().keys() == explicit.state_dict().keys()
    for key in default.state_dict():
        torch.testing.assert_close(
            default.state_dict()[key], explicit.state_dict()[key], rtol=0, atol=0
        )
    assert not any(
        isinstance(module, torch.nn.Dropout) for module in default.graph_convs.modules()
    )


def test_seed_override_and_caller_rng():
    zero = create_model(**args())
    one = create_model(**args(), initialization_seed=1)
    assert any(
        not torch.equal(zero.state_dict()[key], one.state_dict()[key])
        for key in zero.state_dict()
    )
    torch.manual_seed(1)
    caller = create_model(**args(), initialization_seed=None)
    for key in one.state_dict():
        torch.testing.assert_close(
            caller.state_dict()[key], one.state_dict()[key], rtol=0, atol=0
        )


def test_sage_dropout_is_stochastic_only_during_training():
    model = create_model(**args(), sage_conv_dropout=0.5)
    assert model.global_attn_dropout == 0.25
    assert (
        len([m for m in model.graph_convs.modules() if isinstance(m, torch.nn.Dropout)])
        == 2
    )
    batch = graph()
    model.eval()
    torch.testing.assert_close(model(batch)[0], model(batch)[0], rtol=0, atol=0)
    model.train()
    first = model(batch)[0]
    assert any(not torch.equal(first, model(batch)[0]) for _ in range(4))
    model(batch)[0].sum().backward()
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )


@pytest.mark.parametrize("value", [-0.1, 1.0, float("nan")])
def test_invalid_sage_dropout_is_rejected(value):
    with pytest.raises(ValueError, match="sage_conv_dropout"):
        create_model(**args(), sage_conv_dropout=value)


def test_sage_option_is_not_silently_used_by_other_models():
    kw = args()
    kw["mpnn_type"] = "GIN"
    with pytest.raises(ValueError, match="only by SAGE"):
        create_model(**kw, sage_conv_dropout=0.1)


def test_huber_values_gradients_and_leaky_relu_slope():
    pred = torch.tensor([0.0, 1.0, 3.0], requires_grad=True)
    loss = loss_function_selection("huber")(pred, torch.zeros_like(pred))
    torch.testing.assert_close(loss, torch.tensor(1.0))
    loss.backward()
    torch.testing.assert_close(pred.grad, torch.tensor([0.0, 1 / 3, 1 / 3]))
    torch.testing.assert_close(
        activation_function_selection("lrelu_001")(torch.tensor([-2.0, 1.0])),
        torch.tensor([-0.02, 1.0]),
    )


def test_configuration_factory_forwards_paper_options():
    import json
    from pathlib import Path

    path = (
        Path(__file__).resolve().parents[1]
        / "examples/mechanics/fatigue_indicator_prediction/paper_config.json"
    )
    config = json.loads(path.read_text())["NeuralNetwork"]
    config["Architecture"]["initialization_seed"] = 19
    model = create_model_config(config, use_gpu=False)
    dropouts = [
        m for m in model.graph_convs.modules() if isinstance(m, torch.nn.Dropout)
    ]
    assert len(dropouts) == 3 and all(m.p == 0.1 for m in dropouts)
    config["Architecture"]["initialization_seed"] = 20
    different = create_model_config(config, use_gpu=False)
    assert not torch.equal(
        model.graph_convs[0].module_0.lin_l.weight,
        different.graph_convs[0].module_0.lin_l.weight,
    )

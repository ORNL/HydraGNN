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
"""Registry mapping ``mpnn_type`` names to model builder functions.

Each builder receives a namespace ``p`` holding every argument of
``hydragnn.models.create.create_model`` and returns an un-moved model.
Family-specific options live on settings objects (``p.allscaip``, ``p.uma``,
``p.equivariant_attn``) from ``hydragnn.model_settings``.
New architectures register themselves with ``@register_model("Name")``.
"""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Callable, Dict, FrozenSet, Optional

from hydragnn.models.gin_stack import GINStack
from hydragnn.models.pna_stack import PNAStack
from hydragnn.models.pna_plus_stack import PNAPlusStack
from hydragnn.models.gat_stack import GATStack
from hydragnn.models.mfc_stack import MFCStack
from hydragnn.models.cgcnn_stack import CGCNNStack
from hydragnn.models.sage_stack import SAGEStack
from hydragnn.models.scf_stack import SCFStack
from hydragnn.models.dime_stack import DIMEStack
from hydragnn.models.egcl_stack import EGCLStack
from hydragnn.models.pna_eq_stack import PNAEqStack
from hydragnn.models.painn_stack import PAINNStack
from hydragnn.models.mace_stack import MACEStack
from hydragnn.models.allscaip_stack import AllScAIPStack
from hydragnn.models.uma_stack import UMAStack
from hydragnn.models.heterogeneous import (
    HeteroGINStack,
    HeteroSAGEStack,
    HeteroGATStack,
    HeteroPNAStack,
    HeteroHGTStack,
    HeteroHEATStack,
    HeteroRGATStack,
)

from hydragnn.models.composite import CompositeNeuralOperator
from hydragnn.models.deeponet import DeepONet
from hydragnn.models.fluxgnn import FluxGNN
from hydragnn.models.fno import FNO
from hydragnn.models.gino import GINO
from hydragnn.models.gsno import GSNO
from hydragnn.models.meshgraphnet import MeshGraphNet
from hydragnn.models.multiscale_meshgraphnet import MultiscaleMeshGraphNet
from hydragnn.models.rigno import RIGNO

ModelBuilder = Callable[[SimpleNamespace], object]


@dataclass(frozen=True)
class Capabilities:
    """What a registered model accepts and produces.

    ``reference`` records the paper and, for faithful ports, the pinned
    upstream commit; ``"inspired"`` marks a non-faithful variant.
    """

    output_levels: FrozenSet[str] = frozenset({"node", "graph"})
    requires: FrozenSet[str] = frozenset()
    reference: Optional[str] = None


MODEL_REGISTRY: Dict[str, ModelBuilder] = {}
MODEL_CAPABILITIES: Dict[str, Capabilities] = {}


def register_model(name: str, capabilities: Optional[Capabilities] = None):
    def decorator(builder: ModelBuilder) -> ModelBuilder:
        if name in MODEL_REGISTRY:
            raise ValueError(f"Model '{name}' is already registered")
        MODEL_REGISTRY[name] = builder
        MODEL_CAPABILITIES[name] = capabilities or Capabilities()
        return builder

    return decorator


def get_capabilities(name: str) -> Capabilities:
    get_model_builder(name)
    return MODEL_CAPABILITIES[name]


def get_model_builder(name: str) -> ModelBuilder:
    try:
        return MODEL_REGISTRY[name]
    except KeyError:
        raise ValueError("Unknown mpnn_type: {0}".format(name)) from None


def available_models():
    return sorted(MODEL_REGISTRY)


# ---------------------------------------------------------------------------
# Shared argument groups
# ---------------------------------------------------------------------------


def _base_args(p):
    """Positional arguments shared by every Base subclass, after model-specific ones."""
    return (
        p.input_dim,
        p.hidden_dim,
        p.output_dim,
        p.pe_dim,
        p.global_attn_engine,
        p.global_attn_type,
        p.global_attn_heads,
        p.output_type,
        p.output_heads,
        p.activation_function,
        p.loss_function_type,
        p.equivariance,
    )


def _base_kwargs(p):
    return dict(
        loss_weights=p.task_weights,
        freeze_conv=p.freeze_conv,
        initial_bias=p.initial_bias,
        num_conv_layers=p.num_conv_layers,
        num_nodes=p.num_nodes,
        graph_pooling=p.graph_pooling,
        use_graph_attr_conditioning=p.use_graph_attr_conditioning,
        graph_attr_conditioning_mode=p.graph_attr_conditioning_mode,
    )


def _hetero_kwargs(p):
    return dict(
        graph_attr_dim=p.graph_attr_dim,
        hetero_pooling_mode=p.hetero_pooling_mode,
        node_target_type=p.node_target_type,
        share_relation_weights=p.share_relation_weights,
        metadata=p.metadata,
        node_input_dims=p.node_input_dims,
        attn_only=p.attn_only,
        attn_node_types=p.attn_node_types,
        structural_encoding=p.structural_encoding,
    )


def _require(p, model_name, *names):
    for name in names:
        assert getattr(p, name) is not None, f"{model_name} requires {name} input."


# ---------------------------------------------------------------------------
# Homogeneous models
# ---------------------------------------------------------------------------


@register_model("GIN")
def _build_gin(p):
    return GINStack(
        "inv_node_feat, equiv_node_feat, edge_index",
        "inv_node_feat, edge_index",
        *_base_args(p),
        **_base_kwargs(p),
    )


@register_model("PNA")
def _build_pna(p):
    assert p.pna_deg is not None, "PNA requires degree input."
    return PNAStack(
        "inv_node_feat, equiv_node_feat, edge_index",
        "inv_node_feat, edge_index",
        p.pna_deg,
        p.edge_dim,
        *_base_args(p),
        **_base_kwargs(p),
    )


@register_model("PNAPlus")
def _build_pna_plus(p):
    assert p.pna_deg is not None, "PNAPlus requires degree input."
    _require(p, "PNAPlus", "envelope_exponent", "num_radial", "radius")
    return PNAPlusStack(
        "inv_node_feat, equiv_node_feat, edge_index, rbf",
        "inv_node_feat, edge_index, rbf",
        p.pna_deg,
        p.edge_dim,
        p.envelope_exponent,
        p.num_radial,
        p.radius,
        *_base_args(p),
        **_base_kwargs(p),
    )


@register_model("GAT")
def _build_gat(p):
    # FIXME: expose options to users
    heads = 6
    negative_slope = 0.05
    return GATStack(
        "inv_node_feat, equiv_node_feat, edge_index",
        "inv_node_feat, edge_index",
        heads,
        negative_slope,
        p.edge_dim,
        *_base_args(p),
        **_base_kwargs(p),
    )


@register_model("MFC")
def _build_mfc(p):
    _require(p, "MFC", "max_neighbours")
    return MFCStack(
        "inv_node_feat, equiv_node_feat, edge_index",
        "inv_node_feat, edge_index",
        p.max_neighbours,
        *_base_args(p),
        **_base_kwargs(p),
    )


@register_model("CGCNN")
def _build_cgcnn(p):
    return CGCNNStack(
        "inv_node_feat, equiv_node_feat, edge_index",
        "inv_node_feat, edge_index",
        p.edge_dim,
        *_base_args(p),
        **_base_kwargs(p),
    )


@register_model("SAGE")
def _build_sage(p):
    return SAGEStack(
        "inv_node_feat, equiv_node_feat, edge_index",
        "inv_node_feat, edge_index",
        *_base_args(p),
        **_base_kwargs(p),
        conv_dropout=p.sage_conv_dropout,
    )


@register_model("SchNet")
def _build_schnet(p):
    _require(p, "SchNet", "num_gaussians", "num_filters", "radius")
    return SCFStack(
        "",  # Depends on SchNet usage of edge_features
        "inv_node_feat, equiv_node_feat, edge_index, edge_weight, edge_rbf, edge_shifts",
        p.num_filters,
        p.edge_dim,
        p.num_gaussians,
        p.radius,
        *_base_args(p),
        max_neighbours=p.max_neighbours,
        **_base_kwargs(p),
        **p.equivariant_attn.as_kwargs(),
    )


@register_model("DimeNet")
def _build_dimenet(p):
    _require(
        p,
        "DimeNet",
        "basis_emb_size",
        "envelope_exponent",
        "int_emb_size",
        "out_emb_size",
        "num_after_skip",
        "num_before_skip",
        "num_radial",
        "num_spherical",
        "radius",
    )
    return DIMEStack(
        "inv_node_feat, equiv_node_feat, rbf, sbf, i, j, idx_kj, idx_ji, num_nodes",
        "",
        p.basis_emb_size,
        p.envelope_exponent,
        p.int_emb_size,
        p.out_emb_size,
        p.num_after_skip,
        p.num_before_skip,
        p.num_radial,
        p.num_spherical,
        p.edge_dim,
        p.radius,
        *_base_args(p),
        max_neighbours=p.max_neighbours,
        **_base_kwargs(p),
        **p.equivariant_attn.as_kwargs(),
    )


@register_model("EGNN")
def _build_egnn(p):
    return EGCLStack(
        "inv_node_feat, equiv_node_feat, edge_index, edge_attr, edge_shifts",
        "",
        p.edge_dim,
        *_base_args(p),
        max_neighbours=p.max_neighbours,
        **_base_kwargs(p),
    )


@register_model("PAINN")
def _build_painn(p):
    return PAINNStack(
        "inv_node_feat, equiv_node_feat, edge_index, diff, dist",
        "inv_node_feat, equiv_node_feat, edge_index, diff, dist",
        p.edge_dim,
        p.num_radial,
        p.radius,
        *_base_args(p),
        **_base_kwargs(p),
        **p.equivariant_attn.as_kwargs(),
    )


@register_model("PNAEq")
def _build_pnaeq(p):
    assert p.pna_deg is not None, "PNAEq requires degree input."
    return PNAEqStack(
        "inv_node_feat, equiv_node_feat, edge_index, edge_rbf, edge_vec",
        "inv_node_feat, equiv_node_feat, edge_index, edge_rbf, edge_vec",
        p.pna_deg,
        p.edge_dim,
        p.num_radial,
        p.radius,
        *_base_args(p),
        **_base_kwargs(p),
        **p.equivariant_attn.as_kwargs(),
    )


@register_model("MACE")
def _build_mace(p):
    _require(p, "MACE", "radius", "num_radial", "max_ell", "node_max_ell")
    assert p.max_ell >= 1, "MACE requires max_ell >= 1."
    assert p.node_max_ell >= 1, "MACE requires node_max_ell >= 1."
    return MACEStack(
        "node_attributes, equiv_node_feat, inv_node_feat, edge_attributes, edge_features, edge_index",
        "node_attributes, edge_attributes, edge_features, edge_index",
        p.radius,
        p.radial_type,
        p.distance_transform,
        p.num_radial,
        p.edge_dim,
        p.max_ell,
        p.node_max_ell,
        p.avg_num_neighbors,
        p.envelope_exponent,
        p.correlation,
        *_base_args(p),
        **_base_kwargs(p),
        **p.equivariant_attn.as_kwargs(),
    )


@register_model("AllScAIP")
def _build_allscaip(p):
    _require(p, "AllScAIP", "radius", "max_neighbours")
    # input_args/conv_args are unused at runtime; AllScAIP does its own message passing.
    return AllScAIPStack(
        "inv_node_feat, equiv_node_feat",
        "inv_node_feat",
        p.radius,
        p.max_neighbours,
        p.allscaip.num_heads,
        p.allscaip.freq_list,
        p.allscaip.atten_name,
        p.allscaip.use_node_path,
        p.allscaip.use_sincx_mask,
        p.allscaip.use_freq_mask,
        p.allscaip.max_num_elements,
        p.allscaip.knn_soft,
        p.allscaip.distance_function,
        p.allscaip.normalization,
        p.allscaip.mlp_dropout,
        p.allscaip.atten_dropout,
        p.allscaip.use_residual_scaling,
        p.allscaip.regress_stress,
        p.allscaip.dataset_list,
        p.allscaip.use_chunked_graph,
        p.allscaip.graph_chunk_size,
        p.allscaip.knn_use_low_mem,
        *_base_args(p),
        **_base_kwargs(p),
    )


@register_model("UMA")
def _build_uma(p):
    _require(p, "UMA", "radius", "max_neighbours", "max_ell", "num_radial")
    return UMAStack(
        "inv_node_feat, equiv_node_feat, edge_index",
        "inv_node_feat, edge_index",
        p.radius,
        p.max_neighbours,
        p.max_ell,
        p.num_radial,
        p.uma.mmax,
        p.uma.grid_resolution,
        p.uma.edge_channels,
        p.uma.hidden_channels,
        p.uma.norm_type,
        p.uma.ff_type,
        p.uma.use_chg_spin,
        p.uma.max_num_elements,
        p.uma.variant,
        p.uma.num_experts,
        p.uma.moe_dropout,
        p.uma.use_composition_embedding,
        p.periodic_boundary_conditions,
        *_base_args(p),
        uma_equivariant_vector_head=p.uma.equivariant_vector_head,
        uma_vector_head_index=p.uma.vector_head_index,
        **_base_kwargs(p),
    )


# ---------------------------------------------------------------------------
# PDE operator models
# ---------------------------------------------------------------------------


@register_model(
    "MeshGraphNet",
    Capabilities(
        output_levels=frozenset({"node", "face", "cell", "query"}),
        requires=frozenset({"pos", "edge_index"}),
        reference="Pfaff et al. 2021, arXiv:2010.03409 (single-mesh variant)",
    ),
)
def _build_meshgraphnet(p):
    if p.global_attn_engine or p.pe_dim:
        raise ValueError("MeshGraphNet does not support global attention or pe_dim")
    if p.use_graph_attr_conditioning:
        raise ValueError("MeshGraphNet does not support graph_attr conditioning")
    return MeshGraphNet(
        p.input_dim,
        p.hidden_dim,
        p.output_dim,
        p.output_type,
        p.num_conv_layers,
        activation_function=p.activation_function,
        loss_function_type=p.loss_function_type,
        loss_weights=p.task_weights,
        mlp_layers=p.mgn.mlp_layers,
        spatial_dim=p.mgn.spatial_dim,
        conservative_faces=p.mgn.conservative_faces,
        freeze_conv=p.freeze_conv,
    )


@register_model(
    "MultiscaleMeshGraphNet",
    Capabilities(
        output_levels=frozenset({"node", "face", "cell", "query"}),
        requires=frozenset(
            {
                "pos",
                "edge_index",
                "coarse_pos",
                "coarse_edge_index",
                "coarse_boundary_node_mask",
                "down_index",
                "up_index",
            }
        ),
        reference="Fortunato et al. 2022, arXiv:2210.00612 (two-level MS-MGN)",
    ),
)
def _build_multiscale_meshgraphnet(p):
    if p.global_attn_engine or p.pe_dim:
        raise ValueError(
            "MultiscaleMeshGraphNet does not support global attention or pe_dim"
        )
    if p.use_graph_attr_conditioning:
        raise ValueError(
            "MultiscaleMeshGraphNet does not support graph_attr conditioning"
        )
    return MultiscaleMeshGraphNet(
        p.input_dim,
        p.hidden_dim,
        p.output_dim,
        p.output_type,
        p.num_conv_layers,
        activation_function=p.activation_function,
        loss_function_type=p.loss_function_type,
        loss_weights=p.task_weights,
        mlp_layers=p.mgn.mlp_layers,
        spatial_dim=p.mgn.spatial_dim,
        conservative_faces=p.mgn.conservative_faces,
        schedule=p.msmgn.schedule,
        freeze_conv=p.freeze_conv,
    )


@register_model(
    "RIGNO",
    Capabilities(
        output_levels=frozenset({"node", "query"}),
        requires=frozenset(
            {
                "rigno_x",
                "rigno_rpos",
                "rigno_rradius",
                "rigno_p2r_index",
                "rigno_r2r_index",
                "rigno_r2p_index",
            }
        ),
        reference=(
            "Mousavi et al. 2025, arXiv:2501.19205, "
            "camlab-ethz/rigno (non-periodic port)"
        ),
    ),
)
def _build_rigno(p):
    if p.global_attn_engine or p.pe_dim:
        raise ValueError("RIGNO does not support global attention or pe_dim")
    if p.use_graph_attr_conditioning:
        raise ValueError("RIGNO does not support graph_attr conditioning")
    return RIGNO(
        p.input_dim,
        p.hidden_dim,
        p.output_dim,
        p.output_type,
        p.num_conv_layers,
        activation_function=p.activation_function,
        loss_function_type=p.loss_function_type,
        loss_weights=p.task_weights,
        mlp_layers=p.rigno.mlp_layers,
        edge_masking=p.rigno.edge_masking,
        overlap_p2r=p.rigno.overlap_p2r,
        overlap_r2p=p.rigno.overlap_r2p,
        concat_time=p.rigno.concat_time,
        time_conditioning=p.rigno.time_conditioning,
        spatial_dim=p.rigno.spatial_dim,
        freeze_conv=p.freeze_conv,
    )


@register_model(
    "FluxGNN",
    Capabilities(
        output_levels=frozenset({"cell", "face"}),
        requires=frozenset({"cell_x", "face_index", "cell_volume"}),
        reference=(
            "inspired: Horie & Mitsume 2024 (ICML), "
            "yellowshippo/fluxgnn-icml2024@d4d44497"
        ),
    ),
)
def _build_fluxgnn(p):
    if p.global_attn_engine or p.pe_dim:
        raise ValueError("FluxGNN does not support global attention or pe_dim")
    if p.use_graph_attr_conditioning:
        raise ValueError("FluxGNN does not support graph_attr conditioning")
    return FluxGNN(
        p.input_dim,
        p.hidden_dim,
        p.output_dim,
        p.output_type,
        p.num_conv_layers,
        activation_function=p.activation_function,
        loss_function_type=p.loss_function_type,
        loss_weights=p.task_weights,
        layout=p.fluxgnn.layout,
        dt=p.fluxgnn.dt,
        spatial_dim=p.fluxgnn.spatial_dim,
        mlp_layers=p.fluxgnn.mlp_layers,
        advection=p.fluxgnn.advection,
        diffusion=p.fluxgnn.diffusion,
        boundary=p.fluxgnn.boundary,
        num_bface_tags=p.fluxgnn.num_bface_tags,
        source=p.fluxgnn.source,
        freeze_conv=p.freeze_conv,
    )


_NEURALOP = "neuraloperator/neuraloperator@a6648eee"


def _reject_unsupported(name, p):
    if p.global_attn_engine or p.pe_dim:
        raise ValueError(f"{name} does not support global attention or pe_dim")
    if p.use_graph_attr_conditioning:
        raise ValueError(f"{name} does not support graph_attr conditioning")


def _operator_args(p):
    return (p.input_dim, p.hidden_dim, p.output_dim, p.output_type, p.num_conv_layers)


def _operator_kwargs(p):
    return dict(
        activation_function=p.activation_function,
        loss_function_type=p.loss_function_type,
        loss_weights=p.task_weights,
        freeze_conv=p.freeze_conv,
    )


@register_model(
    "FNO",
    Capabilities(
        output_levels=frozenset({"node"}),
        requires=frozenset({"grid_shape"}),
        reference=f"Li et al. 2021 (ICLR), arXiv:2010.08895, {_NEURALOP}",
    ),
)
def _build_fno(p):
    _reject_unsupported("FNO", p)
    return FNO(
        *_operator_args(p),
        n_modes=p.fno.n_modes,
        lifting_channel_ratio=p.fno.lifting_channel_ratio,
        projection_channel_ratio=p.fno.projection_channel_ratio,
        positional_embedding=p.fno.positional_embedding,
        domain_padding=p.fno.domain_padding,
        channel_mlp_expansion=p.fno.channel_mlp_expansion,
        **_operator_kwargs(p),
    )


@register_model(
    "GINO",
    Capabilities(
        output_levels=frozenset({"node", "query"}),
        requires=frozenset({"pos"}),
        reference=f"Li et al. 2023 (NeurIPS), arXiv:2309.00583, {_NEURALOP}",
    ),
)
def _build_gino(p):
    _reject_unsupported("GINO", p)
    g = p.gino
    return GINO(
        *_operator_args(p),
        coord_dim=g.coord_dim,
        n_modes=g.n_modes,
        latent_resolution=g.latent_resolution,
        box_min=g.box_min,
        box_max=g.box_max,
        in_radius=g.in_radius,
        out_radius=g.out_radius,
        fno_in_channels=g.fno_in_channels,
        embed_channels=g.embed_channels,
        embed_max_positions=g.embed_max_positions,
        in_channel_mlp_hidden_layers=g.in_channel_mlp_hidden_layers,
        out_channel_mlp_hidden_layers=g.out_channel_mlp_hidden_layers,
        lifting_channel_ratio=g.lifting_channel_ratio,
        projection_channel_ratio=g.projection_channel_ratio,
        channel_mlp_expansion=g.channel_mlp_expansion,
        **_operator_kwargs(p),
    )


@register_model(
    "GSNO",
    Capabilities(
        output_levels=frozenset({"node"}),
        requires=frozenset({"gsno_basis"}),
        reference="Graph Spectral Neural Operator (paper sources, sec. Methods)",
    ),
)
def _build_gsno(p):
    _reject_unsupported("GSNO", p)
    g = p.gsno
    return GSNO(
        *_operator_args(p),
        spatial_modes=g.spatial_modes,
        temporal_modes=g.temporal_modes,
        input_time_steps=g.input_time_steps,
        output_time_steps=g.output_time_steps,
        projection_channels=g.projection_channels,
        tie_degenerate=g.tie_degenerate,
        **_operator_kwargs(p),
    )


@register_model(
    "DeepONet",
    Capabilities(
        output_levels=frozenset({"node", "query"}),
        requires=frozenset({"pos"}),
        reference=(
            "Lu et al. 2021 (Nat. Mach. Intell.), doi:10.1038/s42256-021-00302-5; "
            "semantics follow lululxvi/deepxde"
        ),
    ),
)
def _build_deeponet(p):
    _reject_unsupported("DeepONet", p)
    d = p.deeponet
    return DeepONet(
        *_operator_args(p),
        num_sensors=d.num_sensors,
        sensor_channels=d.sensor_channels,
        branch_layers=d.branch_layers,
        trunk_layers=d.trunk_layers,
        basis_dim=d.basis_dim,
        multi_output_strategy=d.multi_output_strategy,
        stacked=d.stacked,
        coord_dim=d.coord_dim,
        **_operator_kwargs(p),
    )


@register_model(
    "CompositeNeuralOperator",
    Capabilities(
        output_levels=frozenset({"node", "cell", "face", "query"}),
        # Data needs depend on the pipeline; the model validates them.
        requires=frozenset(),
        reference="inspired: HydraGNN-native hybrid of MeshGraphNet/RIGNO/GSNO blocks",
    ),
)
def _build_composite(p):
    _reject_unsupported("CompositeNeuralOperator", p)
    c = p.composite
    return CompositeNeuralOperator(
        *_operator_args(p),
        encoder=c.encoder,
        processors=c.processors,
        decoders=c.decoders,
        mlp_layers=c.mlp_layers,
        spatial_dim=c.spatial_dim,
        **_operator_kwargs(p),
    )


# ---------------------------------------------------------------------------
# Heterogeneous models
# ---------------------------------------------------------------------------


def _build_hetero(cls, p, *model_args):
    return cls(
        *model_args,
        p.edge_dim,
        *_base_args(p),
        **_base_kwargs(p),
        **_hetero_kwargs(p),
    )


@register_model("HeteroGIN")
def _build_hetero_gin(p):
    return _build_hetero(HeteroGINStack, p)


@register_model("HeteroSAGE")
def _build_hetero_sage(p):
    return _build_hetero(HeteroSAGEStack, p)


@register_model("HeteroGAT")
def _build_hetero_gat(p):
    heads = 6
    negative_slope = 0.05
    return _build_hetero(HeteroGATStack, p, heads, negative_slope)


@register_model("HeteroPNA")
def _build_hetero_pna(p):
    assert p.pna_deg is not None, "HeteroPNA requires degree input."
    return _build_hetero(HeteroPNAStack, p, p.pna_deg)


@register_model("HeteroRGAT")
def _build_hetero_rgat(p):
    return _build_hetero(
        HeteroRGATStack,
        p,
        p.hetero_attention_heads,
        p.hetero_attention_negative_slope,
    )


@register_model("HeteroHGT")
def _build_hetero_hgt(p):
    return _build_hetero(HeteroHGTStack, p, p.hetero_attention_heads)


@register_model("HeteroHEAT")
def _build_hetero_heat(p):
    return _build_hetero(
        HeteroHEATStack,
        p,
        p.hetero_attention_heads,
        p.hetero_edge_type_emb_dim,
        p.hetero_edge_attr_emb_dim,
    )

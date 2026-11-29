##############################################################################
# Copyright (c) 2024, Oak Ridge National Laboratory                          #
# All rights reserved.                                                       #
#                                                                            #
# This file is part of HydraGNN and is distributed under a BSD 3-clause      #
# license. For the licensing terms see the LICENSE file in the top-level     #
# directory.                                                                 #
#                                                                            #
# SPDX-License-Identifier: BSD-3-Clause                                      #
##############################################################################

from torch import nn
from torch_geometric.nn import SAGEConv, Sequential

from .base import Base


class SAGEStack(Base):
    def __init__(self, *args, conv_dropout=0.0, **kwargs):
        if not 0.0 <= conv_dropout < 1.0:
            raise ValueError("conv_dropout must be in [0, 1)")
        self.conv_dropout = float(conv_dropout)
        self.is_edge_model = False  # specify that mpnn cannot handle edge features
        super().__init__(*args, **kwargs)

    def get_conv(self, input_dim, output_dim, edge_dim=None):
        sage = SAGEConv(
            in_channels=input_dim,
            out_channels=output_dim,
        )

        # A zero probability adds no module, preserving existing state keys.
        layers = [(sage, self.conv_args + " -> inv_node_feat")]
        if self.conv_dropout:
            layers.append(
                (nn.Dropout(self.conv_dropout), "inv_node_feat -> inv_node_feat")
            )
        layers.append(
            (
                lambda inv_node_feat, equiv_node_feat: [
                    inv_node_feat,
                    equiv_node_feat,
                ],
                "inv_node_feat, equiv_node_feat -> inv_node_feat, equiv_node_feat",
            )
        )
        return Sequential(self.input_args, layers)

    def __str__(self):
        return "SAGEStack"

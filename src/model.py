import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing, global_mean_pool


class EdgeConv(MessagePassing):
    """Edge-conditioned message passing layer incorporating bond geometry."""

    def __init__(self, in_channels: int, edge_in_channels: int, out_channels: int):
        super().__init__(aggr="mean")
        self.mlp = nn.Sequential(
            nn.Linear(2 * in_channels + edge_in_channels, out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels),
        )

    def forward(self, x, edge_index, edge_attr):
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_i, x_j, edge_attr):
        return self.mlp(torch.cat([x_i, x_j, edge_attr], dim=1))


class BandPredictorGNN(nn.Module):
    """GNN predicting graphene electronic band structures from crystal graph + lattice vectors."""

    def __init__(
        self,
        node_in_features: int,
        edge_in_features: int,
        global_in_features: int,
        hidden_channels: int,
        out_features: int,
    ):
        super().__init__()
        self.node_embed = nn.Linear(node_in_features, hidden_channels)
        self.conv1 = EdgeConv(hidden_channels, edge_in_features, hidden_channels)
        self.conv2 = EdgeConv(hidden_channels, edge_in_features, hidden_channels)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_channels + global_in_features, hidden_channels * 2),
            nn.ReLU(),
            nn.Linear(hidden_channels * 2, hidden_channels * 2),
            nn.ReLU(),
            nn.Linear(hidden_channels * 2, out_features),
        )

    def forward(self, data):
        x, edge_index, edge_attr, u, batch = (
            data.x,
            data.edge_index,
            data.edge_attr,
            data.u,
            data.batch,
        )
        x = self.node_embed(x)
        x = self.conv1(x, edge_index, edge_attr).relu()
        x = self.conv2(x, edge_index, edge_attr).relu()
        graph_embed = global_mean_pool(x, batch)
        combined_embed = torch.cat([graph_embed, u], dim=1)
        return self.mlp(combined_embed)

from abc import ABC, abstractmethod

from torch.nn import Sequential as Seq, Linear as Lin, ReLU, BatchNorm1d as BN, Dropout
from torch import nn as nn
import torch
from torch.nn.parameter import Parameter
import math
from torch_scatter import scatter_sum


class PositionEncoding(nn.Module, ABC):
    """Base class for scalar and vector edge encodings.

    Attention calls the module by keyword. Declare only the inputs you need
    and accept **kwargs for the rest. The first output feeds attention.
    Any remaining outputs become pos_features in the same slot one layer later.
    """

    @abstractmethod
    def forward(self, dist: torch.Tensor, *, prev_encoding=None, pos_features=(), **kwargs):
        """Return a tensor or (encoding, *next_features) as a tuple or list.

        prev_encoding is the previous value used in attention (after gating
        for vectors). pos_features contains the unmodified optional outputs.
        """
        raise NotImplementedError


def mlp(channels, use_bn=True, use_dropout=True, drop_prob=0.3):
    net = [([Lin(channels[i - 1], channels[i])], channels[i]) for i in range(1, len(channels))]
    net = [(n + [ReLU()], c) for n, c in net[:-1]] + [net[-1]]

    if use_bn:
        net = [(n + [BN(c)], c) for n, c in net[:-1]] + [net[-1]]
    if use_dropout:
        net = [(n + [Dropout(drop_prob)], c) for n, c in net[:-1]] + [net[-1]]
    net = [Seq(*n) for n, _ in net]
    net = Seq(*net)
    return net


def cosine_cutoff(dist: torch.Tensor, cutoff: float) -> torch.Tensor:
    """Return cosine weights for 0 <= dist < cutoff and zero elsewhere."""
    out = torch.zeros_like(dist)
    mask = (dist >= 0) & (dist < cutoff)
    x = dist[mask] / cutoff
    out[mask] = 0.5 * (torch.cos(torch.pi * x) + 1.0)
    return out


class AtomSpecWithSpatialNodeInitialize(nn.Module):
    def __init__(self, max_atomic_num, rbf_dim, d_max, s, d_model, cutoff, *, use_layer_norm=True):
        super(AtomSpecWithSpatialNodeInitialize, self).__init__()
        self.value_pos_encoding_proj = Parameter(
            torch.randn(
                (d_model, rbf_dim),
            ) / math.sqrt(rbf_dim)
        )

        self.mu_points = Parameter(torch.linspace(
            d_max / rbf_dim,
            d_max,
            rbf_dim
        ), requires_grad=False)
        sigma = s * (d_max - d_max / rbf_dim) / (rbf_dim - 1)
        self.inv_sigma_pow2_div2 = 1 / (2 * sigma * sigma)

        self.embeddings = nn.Embedding(
            max_atomic_num + 1,
            d_model
        )

        self.proj_hidden = Parameter(
            torch.randn(d_model*2, d_model)/math.sqrt(2*d_model)
        )
        self.activation = nn.SiLU()
        self.layer_norm = nn.LayerNorm(d_model) if use_layer_norm else nn.Identity()
        self.out_proj = Parameter(
            torch.randn(d_model, d_model)/math.sqrt(d_model)
        )

        self.cutoff = cutoff

    def forward(self, z, pos, edge_index):
        embeddings_z = self.embeddings(z) # [N, D]

        dist = torch.linalg.norm(pos[edge_index[0]]-pos[edge_index[1]], dim=-1)
        distance_rbf = dist[:, None] - self.mu_points[None, :]
        value_pos_encoding = torch.exp(-self.inv_sigma_pow2_div2 * distance_rbf * distance_rbf)
        value_pos_encoding = (self.value_pos_encoding_proj[None, :, :] @ value_pos_encoding[:, :, None])[:, :, 0]  # [E, D]
        value_pos_encoding = value_pos_encoding * cosine_cutoff(dist, self.cutoff).unsqueeze(-1)

        aggregated_encoding = scatter_sum(
            value_pos_encoding * embeddings_z[edge_index[1]], edge_index[0], dim=0
        ) #[N, D]

        out = self.activation(
            self.layer_norm(
                torch.concatenate([aggregated_encoding, embeddings_z], dim=-1) @ self.proj_hidden
            )
        ) @ self.out_proj

        return out

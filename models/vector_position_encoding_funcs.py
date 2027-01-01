import torch
from torch import nn
from torch.nn import Parameter
import math
from models.utils import PositionEncoding


class RBFEncoding(PositionEncoding):
    def __init__(self, rbf_dim, d_max, s, d_model):
        super(RBFEncoding, self).__init__()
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

    def forward(self, dist, *args, **kwargs):
        distance_rbf = dist[:, None] - self.mu_points[None, :]
        value_pos_encoding = torch.exp(-self.inv_sigma_pow2_div2 * distance_rbf * distance_rbf)
        value_pos_encoding = (self.value_pos_encoding_proj[None, :, :] @ value_pos_encoding[:, :, None])[:, :, 0]  # [E, D]

        return [value_pos_encoding]


class RBFWithAtomSpecEncoding(PositionEncoding):
    def __init__(self, rbf_dim, d_max, s, d_model, nhead):
        super(RBFWithAtomSpecEncoding, self).__init__()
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

        self.spec_proj = Parameter(
            torch.randn((d_model, d_model))/math.sqrt(d_model)
        )

    def forward(
        self, dist, pos, query, key, hidden_states, edge_index,
        prev_attn_weights=None, prev_encoding=None, pos_features=(), **kwargs,
    ):
        N, H, D = query.shape
        E = edge_index.size(-1)

        distance_rbf = dist[:, None] - self.mu_points[None, :]
        value_pos_encoding = torch.exp(-self.inv_sigma_pow2_div2 * distance_rbf * distance_rbf)
        value_pos_encoding = (self.value_pos_encoding_proj[None, :, :] @ value_pos_encoding[:, :, None])[:, :, 0]  # [E, D]

        value_pos_encoding = value_pos_encoding * ((query[edge_index[0]] + key[edge_index[1]])/math.sqrt(2)).reshape(E, H*D) @ self.spec_proj

        return [value_pos_encoding]


class RBFWithAtomSpecMulEncoding(PositionEncoding):
    def __init__(self, rbf_dim, d_max, s, d_model, nhead):
        super(RBFWithAtomSpecMulEncoding, self).__init__()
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

        self.spec_proj = Parameter(
            torch.randn((d_model, d_model))/math.sqrt(d_model)
        )

    def forward(
        self, dist, pos, query, key, hidden_states, edge_index,
        prev_attn_weights=None, prev_encoding=None, pos_features=(), **kwargs,
    ):
        N, H, D = query.shape
        E = edge_index.size(-1)

        distance_rbf = dist[:, None] - self.mu_points[None, :]
        value_pos_encoding = torch.exp(-self.inv_sigma_pow2_div2 * distance_rbf * distance_rbf)
        value_pos_encoding = (self.value_pos_encoding_proj[None, :, :] @ value_pos_encoding[:, :, None])[:, :, 0]  # [E, D]

        value_pos_encoding = value_pos_encoding * (query[edge_index[0]]*key[edge_index[1]]).reshape(E, H*D) @ self.spec_proj

        return [value_pos_encoding]


class RBFWithAtomSpecConcatEncoding(PositionEncoding):
    def __init__(self, rbf_dim, d_max, s, d_model, nhead):
        super(RBFWithAtomSpecConcatEncoding, self).__init__()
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

        self.spec_proj = Parameter(
            torch.randn((2*d_model, d_model))/math.sqrt(2*d_model)
        )

    def forward(
        self, dist, pos, query, key, hidden_states, edge_index,
        prev_attn_weights=None, prev_encoding=None, pos_features=(), **kwargs,
    ):
        N, H, D = query.shape
        E = edge_index.size(-1)

        distance_rbf = dist[:, None] - self.mu_points[None, :]
        value_pos_encoding = torch.exp(-self.inv_sigma_pow2_div2 * distance_rbf * distance_rbf)
        value_pos_encoding = (self.value_pos_encoding_proj[None, :, :] @ value_pos_encoding[:, :, None])[:, :, 0]  # [E, D]

        value_pos_encoding = torch.concatenate([value_pos_encoding, ((hidden_states[edge_index[0]]+hidden_states[edge_index[1]])/math.sqrt(2)).reshape(E, H*D)], dim=-1) @ self.spec_proj

        return [value_pos_encoding]


VECTOR_ENCODINGS = {
    "rbf": RBFEncoding,
    "rbf_w_atom_spec": RBFWithAtomSpecEncoding,
    "rbf_w_atom_spec_mul": RBFWithAtomSpecMulEncoding,
    "rbf_w_atom_spec_concat": RBFWithAtomSpecConcatEncoding,
}


class VectorGate(nn.Module):
    """Gate an edge encoding before splitting it into attention heads."""

    # Config name -> (gate input, activation).
    MODES = {
        "proj_silu_mul_input": ("encoding", nn.SiLU),
        "proj_silu_mul_value": ("value", nn.SiLU),
        "hidden_proj_silu": ("hidden", nn.SiLU),
        "hidden_pair_proj_silu": ("pair", nn.SiLU),
        "proj_sigmoid_mul_value": ("value", nn.Sigmoid),
    }

    def __init__(self, mode, embed_dim):
        super().__init__()
        if not isinstance(mode, str) or mode not in self.MODES:
            raise NotImplementedError(f"Unknown vector gate {mode!r}")
        self.source, activation = self.MODES[mode]
        self.act = activation()
        self.proj = Parameter(torch.randn(embed_dim, embed_dim) / math.sqrt(embed_dim))

    def forward(self, encoding, value, hidden_states, edge_index):
        i, j = edge_index
        if self.source == "encoding":
            x = encoding
        elif self.source == "value":
            x = value.reshape(value.size(0), -1)[j]
        elif self.source == "hidden":
            x = hidden_states.reshape(hidden_states.size(0), -1)[j]
        elif self.source == "pair":
            hidden = hidden_states.reshape(hidden_states.size(0), -1)
            x = (hidden[i] + hidden[j]) / math.sqrt(2)
        else:
            raise NotImplementedError(f"Unknown vector gate input {self.source!r}")
        return self.act(x @ self.proj) * encoding

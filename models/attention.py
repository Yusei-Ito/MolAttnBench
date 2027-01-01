# mypy: allow-untyped-defs
import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn.init import constant_, xavier_normal_, xavier_uniform_
from torch.nn.parameter import Parameter

from torch.nn.modules.linear import NonDynamicallyQuantizableLinear
from torch.nn.modules.module import Module

from torch_scatter import scatter_sum
from torch_scatter.composite import scatter_softmax

from models.utils import PositionEncoding
from models.scalar_position_encoding_funcs import SCALAR_ENCODINGS
from models.vector_position_encoding_funcs import VECTOR_ENCODINGS, VectorGate


def _build_encodings(params, kind, registry, modes):
    """Instantiate each slot independently, even when names are repeated."""
    encodings = []
    for name in modes:
        if name == "no":
            encodings.append(None)
            continue
        if name not in registry:
            choices = ", ".join(["no", *registry])
            raise ValueError(f"Unknown {kind} encoding {name!r}. Choose from {choices}")
        cls = registry[name]
        if not issubclass(cls, PositionEncoding):
            raise TypeError(f"{kind} encoding {name!r} must inherit PositionEncoding")
        encodings.append(cls(**params.get(kind, {}).get(name, {})))
    return encodings


def _run_encoding(module, previous, features, inputs):
    """Keep the attention tensor separate from this slot's next-layer state."""
    result = module(prev_encoding=previous, pos_features=tuple(features), **inputs)
    if isinstance(result, Tensor):
        return result, ()
    if isinstance(result, (list, tuple)) and result and isinstance(result[0], Tensor):
        return result[0], tuple(result[1:])
    raise TypeError(f"{type(module).__name__} must return a tensor or (tensor, *features)")


class MultiheadAttention(Module):
    __constants__ = ["batch_first"]
    bias_k: Optional[torch.Tensor]
    bias_v: Optional[torch.Tensor]

    def __init__(
        self,
        embed_dim,
        num_heads,
        dropout=0.0,
        bias=True,
        add_bias_kv=False,
        add_zero_attn=False,
        kdim=None,
        vdim=None,
        batch_first=False,
        position_encoding_params = None,
        attn_type="softmax",
        device=None,
        dtype=None,
    ) -> None:
        if attn_type not in ("softmax", "sigmoid", "silu"):
            raise ValueError(f"Unknown attn_type {attn_type!r}. Choose softmax, sigmoid or silu.")
        if embed_dim <= 0 or num_heads <= 0:
            raise ValueError(
                f"embed_dim and num_heads must be greater than 0,"
                f" got embed_dim={embed_dim} and num_heads={num_heads} instead"
            )
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.position_encoding_params = position_encoding_params

        self.embed_dim = embed_dim
        self.kdim = kdim if kdim is not None else embed_dim
        self.vdim = vdim if vdim is not None else embed_dim

        self.num_heads = num_heads
        self.dropout = dropout
        self.batch_first = batch_first
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == self.embed_dim, (
            "embed_dim must be divisible by num_heads"
        )

        self.in_proj_weight = Parameter(
            torch.empty((3 * embed_dim, embed_dim), **factory_kwargs)
        )
        self.register_parameter("q_proj_weight", None)
        self.register_parameter("k_proj_weight", None)
        self.register_parameter("v_proj_weight", None)

        if bias:
            self.in_proj_bias = Parameter(torch.empty(3 * embed_dim, **factory_kwargs))
        else:
            self.register_parameter("in_proj_bias", None)

        self.out_proj = NonDynamicallyQuantizableLinear(
            embed_dim, embed_dim, bias=bias, **factory_kwargs
        )

        if add_bias_kv:
            self.bias_k = Parameter(torch.empty((1, 1, embed_dim), **factory_kwargs))
            self.bias_v = Parameter(torch.empty((1, 1, embed_dim), **factory_kwargs))
        else:
            self.bias_k = self.bias_v = None

        self.add_zero_attn = add_zero_attn

        method = position_encoding_params["method"]
        self.scalar_position_encoding_mode = method["scalar_feature"]
        self.vector_position_encoding_mode = method["vector_feature"]
        self.vector_gating_mode = method.get("vector_gating", ["no", "no", "no"])
        if len(self.scalar_position_encoding_mode) != 3:
            raise ValueError("scalar_feature requires [inside, outside, external]")
        if len(self.vector_position_encoding_mode) != 3 or len(self.vector_gating_mode) != 3:
            raise ValueError("vector_feature and vector_gating require [inside, outside, external]")

        # Keep module names and construction order compatible with existing checkpoints.
        self.scalar_encoding_in_add, self.scalar_encoding_out, self.scalar_encoding_ext = _build_encodings(
            position_encoding_params, "scalar", SCALAR_ENCODINGS, self.scalar_position_encoding_mode
        )
        encodings = _build_encodings(
            position_encoding_params, "vector", VECTOR_ENCODINGS, self.vector_position_encoding_mode
        )
        self.vector_encoding_in, self.vector_encoding_out, self.vector_encoding_ext = encodings

        gates = []
        for encoding, mode in zip(encodings, self.vector_gating_mode):
            if mode == "no":
                gates.append(None)
            elif isinstance(mode, str) and mode in VectorGate.MODES:
                gates.append(VectorGate(mode, embed_dim) if encoding is not None else None)
            else:
                choices = ", ".join(["no", *VectorGate.MODES])
                raise NotImplementedError(f"Unknown vector gate {mode!r}. Choose from {choices}")
        self.vector_gating_in, self.vector_gating_out, self.vector_gating_ext = gates
        self.attn_type = attn_type

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        xavier_uniform_(self.in_proj_weight)

        if self.in_proj_bias is not None:
            constant_(self.in_proj_bias, 0.0)
            constant_(self.out_proj.bias, 0.0)
        if self.bias_k is not None:
            xavier_normal_(self.bias_k)
        if self.bias_v is not None:
            xavier_normal_(self.bias_v)

    def __setstate__(self, state):
        # Support loading old MultiheadAttention checkpoints generated by v1.1.0
        if "_qkv_same_embed_dim" not in state:
            state["_qkv_same_embed_dim"] = True

        super().__setstate__(state)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        edge_index: Tensor,
        batch: Tensor,
        pos: Optional[Tensor] = None,
        atom_spec: Optional[Tensor] = None,
        attn_weights = None,
        prev_pos_encodings = None,
        pos_features = None,
        pe_kwargs=None,
    ):
        attn_output, attn_output_weights, pos_encodings, pos_features = multi_head_attention_forward(
            query=query,
            key=key,
            value=value,
            edge_index=edge_index,
            batch=batch,
            num_heads=self.num_heads,
            in_proj_weight=self.in_proj_weight,
            in_proj_bias=self.in_proj_bias,
            out_proj_weight=self.out_proj.weight,
            out_proj_bias=self.out_proj.bias,
            scalar_encoding_in_add=self.scalar_encoding_in_add,
            scalar_encoding_out=self.scalar_encoding_out,
            scalar_encoding_ext=self.scalar_encoding_ext,
            vector_encoding_in=self.vector_encoding_in,
            vector_encoding_out=self.vector_encoding_out,
            vector_encoding_ext=self.vector_encoding_ext,
            vector_gating_in=self.vector_gating_in,
            vector_gating_out=self.vector_gating_out,
            vector_gating_ext=self.vector_gating_ext,
            attn_weights=attn_weights,
            prev_pos_encodings = prev_pos_encodings,
            pos_features = pos_features,
            pos = pos,
            atom_spec=atom_spec,
            attn_type=self.attn_type,
            pe_kwargs=pe_kwargs,
        )

        return attn_output, attn_output_weights, pos_encodings, pos_features


#
# multihead attention
#


def _in_projection_packed(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    w: Tensor,
    b: Optional[Tensor] = None,
) -> list[Tensor]:
    r"""Perform the in-projection step of the attention operation, using packed weights.

    Output is a triple containing projection tensors for query, key and value.

    Args:
        q, k, v: query, key and value tensors to be projected. For self-attention,
            these are typically the same tensor; for encoder-decoder attention,
            k and v are typically the same tensor. (We take advantage of these
            identities for performance if they are present.) Regardless, q, k and v
            must share a common embedding dimension; otherwise their shapes may vary.
        w: projection weights for q, k and v, packed into a single tensor. Weights
            are packed along dimension 0, in q, k, v order.
        b: optional projection biases for q, k and v, packed into a single tensor
            in q, k, v order.

    Shape:
        Inputs:
        - q: :math:`(..., E)` where E is the embedding dimension
        - k: :math:`(..., E)` where E is the embedding dimension
        - v: :math:`(..., E)` where E is the embedding dimension
        - w: :math:`(E * 3, E)` where E is the embedding dimension
        - b: :math:`E * 3` where E is the embedding dimension

        Output:
        - in output list :math:`[q', k', v']`, each output tensor will have the
            same shape as the corresponding input tensor.
    """
    E = q.size(-1)
    if k is v:
        if q is k:
            # self-attention
            proj = torch.nn.functional.linear(q, w, b)
            # reshape to 3, E and not E, 3 is deliberate for better memory coalescing and keeping same order as chunk()
            proj = (
                proj.unflatten(-1, (3, E))
                .unsqueeze(0)
                .transpose(0, -2)
                .squeeze(-2)
                .contiguous()
            )
            # pyrefly: ignore [bad-return]
            return proj[0], proj[1], proj[2]
        else:
            # encoder-decoder attention
            w_q, w_kv = w.split([E, E * 2])
            if b is None:
                b_q = b_kv = None
            else:
                b_q, b_kv = b.split([E, E * 2])
            q_proj = torch.nn.functional.linear(q, w_q, b_q)
            kv_proj = torch.nn.functional.linear(k, w_kv, b_kv)
            # reshape to 2, E and not E, 2 is deliberate for better memory coalescing and keeping same order as chunk()
            kv_proj = (
                kv_proj.unflatten(-1, (2, E))
                .unsqueeze(0)
                .transpose(0, -2)
                .squeeze(-2)
                .contiguous()
            )
            # pyrefly: ignore [bad-return]
            return (q_proj, kv_proj[0], kv_proj[1])
    else:
        w_q, w_k, w_v = w.chunk(3)
        if b is None:
            b_q = b_k = b_v = None
        else:
            b_q, b_k, b_v = b.chunk(3)
        # pyrefly: ignore [bad-return]
        return torch.nn.functional.linear(q, w_q, b_q), torch.nn.functional.linear(k, w_k, b_k), torch.nn.functional.linear(v, w_v, b_v)


def _in_projection(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    w_q: Tensor,
    w_k: Tensor,
    w_v: Tensor,
    b_q: Optional[Tensor] = None,
    b_k: Optional[Tensor] = None,
    b_v: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Perform the in-projection step of the attention operation.

    This is simply a triple of linear projections,
    with shape constraints on the weights which
    ensure embedding dimension uniformity in the projected outputs.
    Output is a triple containing projection tensors for query, key and value.

    Args:
        q, k, v: query, key and value tensors to be projected.
        w_q, w_k, w_v: weights for q, k and v, respectively.
        b_q, b_k, b_v: optional biases for q, k and v, respectively.

    Shape:
        Inputs:
        - q: :math:`(Qdims..., Eq)` where Eq is the query embedding dimension and Qdims are any
            number of leading dimensions.
        - k: :math:`(Kdims..., Ek)` where Ek is the key embedding dimension and Kdims are any
            number of leading dimensions.
        - v: :math:`(Vdims..., Ev)` where Ev is the value embedding dimension and Vdims are any
            number of leading dimensions.
        - w_q: :math:`(Eq, Eq)`
        - w_k: :math:`(Eq, Ek)`
        - w_v: :math:`(Eq, Ev)`
        - b_q: :math:`(Eq)`
        - b_k: :math:`(Eq)`
        - b_v: :math:`(Eq)`

        Output: in output triple :math:`(q', k', v')`,
         - q': :math:`[Qdims..., Eq]`
         - k': :math:`[Kdims..., Eq]`
         - v': :math:`[Vdims..., Eq]`

    """
    Eq, Ek, Ev = q.size(-1), k.size(-1), v.size(-1)
    if w_q.shape != (Eq, Eq):
        raise AssertionError(
            f"expecting query weights shape of {(Eq, Eq)}, but got {w_q.shape}"
        )
    if w_k.shape != (Eq, Ek):
        raise AssertionError(
            f"expecting key weights shape of {(Eq, Ek)}, but got {w_k.shape}"
        )
    if w_v.shape != (Eq, Ev):
        raise AssertionError(
            f"expecting value weights shape of {(Eq, Ev)}, but got {w_v.shape}"
        )
    if b_q is not None and b_q.shape != (Eq,):
        raise AssertionError(
            f"expecting query bias shape of {(Eq,)}, but got {b_q.shape}"
        )
    if b_k is not None and b_k.shape != (Eq,):
        raise AssertionError(
            f"expecting key bias shape of {(Eq,)}, but got {b_k.shape}"
        )
    if b_v is not None and b_v.shape != (Eq,):
        raise AssertionError(
            f"expecting value bias shape of {(Eq,)}, but got {b_v.shape}"
        )
    return torch.nn.functional.linear(q, w_q, b_q), torch.nn.functional.linear(k, w_k, b_k), torch.nn.functional.linear(v, w_v, b_v)


def multi_head_attention_forward(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    edge_index: Tensor,
    batch: Tensor,
    num_heads: int,
    in_proj_weight: Optional[Tensor],
    in_proj_bias: Optional[Tensor],
    out_proj_weight: Tensor,
    out_proj_bias: Optional[Tensor],
    scalar_encoding_in_add = None,
    scalar_encoding_out = None,
    scalar_encoding_ext = None,
    vector_encoding_in = None,
    vector_encoding_out = None,
    vector_encoding_ext = None,
    vector_gating_in = None,
    vector_gating_out = None,
    vector_gating_ext = None,
    pos: Optional[Tensor] = None,
    atom_spec: Optional[Tensor] = None,
    attn_weights = None,
    prev_pos_encodings=None,
    pos_features = None,
    attn_type="softmax",
    pe_kwargs=None,
):
    #
    # compute in-projection
    #
    if in_proj_weight is None:
        raise AssertionError(
            "use_separate_proj_weight is False but in_proj_weight is None"
        )

    hidden_states = query

    q, k, v = _in_projection_packed(query, key, value, in_proj_weight, in_proj_bias) #[E, D]

    N, D = q.shape
    E = edge_index.size(-1)

    q = q.reshape(N, num_heads, -1)
    k = k.reshape(N, num_heads, -1)
    v = v.reshape(N, num_heads, -1)

    dist = torch.linalg.norm(pos[edge_index[0]]-pos[edge_index[1]], dim=-1)
    inputs = dict(
        dist=dist, pos=pos, edge_index=edge_index, batch=batch, atom_spec=atom_spec,
        query=q, key=k, value=v, hidden_states=hidden_states, prev_attn_weights=attn_weights,
        **(pe_kwargs or {}),
    )
    if prev_pos_encodings is None:
        prev_pos_encodings = [None] * 6
    # Keep the three original vector feature slots first. Append scalar states
    # only for encoders that return them. Never mutate the previous layer's lists.
    pos_features = pos_features or ()
    vector_features = list(pos_features[:3]) or [()] * 3
    scalar_features = list(pos_features[3:]) or [()] * 3

    scalar_values = []
    for i, (module, default) in enumerate((
        (scalar_encoding_in_add, 0.0), (scalar_encoding_out, 1.0), (scalar_encoding_ext, 1.0),
    )):
        if module is None:
            scalar_values.append(default)
            scalar_features[i] = ()
            continue
        encoding, scalar_features[i] = _run_encoding(
            module, prev_pos_encodings[i], scalar_features[i], inputs
        )
        if encoding.shape == (E,):
            encoding = encoding.unsqueeze(-1)
        if encoding.shape not in ((E, 1), (E, num_heads)):
            raise ValueError(f"{type(module).__name__}: expected [E, 1] or [E, H], got {encoding.shape}")
        if i == 0:
            encoding = torch.log(torch.clamp(encoding, min=1e-10))
        scalar_values.append(encoding)

    vector_values = []
    for i, (module, gate, default) in enumerate((
        (vector_encoding_in, vector_gating_in, 1.0),
        (vector_encoding_out, vector_gating_out, 0.0),
        (vector_encoding_ext, vector_gating_ext, 0.0),
    )):
        if module is None:
            vector_values.append(default)
            vector_features[i] = ()
            continue
        encoding, vector_features[i] = _run_encoding(
            module, prev_pos_encodings[len(scalar_values) + i], vector_features[i], inputs
        )
        if encoding.shape not in ((E, D), (E, num_heads, q.size(-1))):
            raise ValueError(f"{type(module).__name__}: expected [E, {D}] or [E, H, D/H], got {encoding.shape}")
        if gate is not None:
            encoding = gate(encoding.reshape(E, D), v, hidden_states, edge_index)
        vector_values.append(encoding.reshape(E, num_heads, q.size(-1)))

    pos_features = vector_features + (scalar_features if any(scalar_features) else [])
    pos_encodings = scalar_values + vector_values
    attn_output, attn_weights = scaled_dot_product_attention(
        q, k, v, edge_index, scalar_values, vector_values, attn_type
    )
    attn_output = F.linear(attn_output.reshape(N, D), out_proj_weight, out_proj_bias)
    return attn_output, attn_weights, pos_encodings, pos_features


def scaled_dot_product_attention(
    query, key, value, edge_index, scalar_values, vector_values, attn_type="softmax",
):
    """Aggregate messages and return the per-edge messages for the next PE layer."""
    scalar_add, scalar_out, scalar_ext = scalar_values
    vector_in, vector_out, vector_ext = vector_values
    i, j = edge_index
    query = query * (1 / math.sqrt(query.size(-1)))

    # Preserve the original multiplication order for each attention type.
    if attn_type == "softmax":
        scores = (query[i] * (key[j] * vector_in)).sum(dim=-1)
        weights = scatter_softmax(scores + scalar_add, i, dim=0)
    elif attn_type in ("sigmoid", "silu"):
        scores = (query[i] * key[j] * vector_in).sum(dim=-1)
        activation = torch.sigmoid if attn_type == "sigmoid" else F.silu
        weights = activation(scores + scalar_add)
    else:
        raise ValueError(f"Unknown attention type {attn_type!r}")

    messages = (weights * scalar_out).unsqueeze(-1) * (value[j] + vector_out)
    output = scatter_sum(messages, i, dim=0)
    if isinstance(vector_ext, Tensor):
        external = scalar_ext.unsqueeze(-1) * vector_ext if isinstance(scalar_ext, Tensor) else vector_ext
        output = output + scatter_sum(external, i, dim=0)
        messages = messages + external
    return output, messages

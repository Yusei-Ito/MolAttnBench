# mypy: allow-untyped-defs
import copy
import warnings
from typing import Any, Callable, Optional, Union

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn.init import xavier_uniform_

from models.attention import MultiheadAttention
from torch.nn.modules.container import ModuleList
from torch.nn.modules.dropout import Dropout
from torch.nn.modules.linear import Linear
from torch.nn.modules.module import Module
from torch.nn.modules.normalization import LayerNorm


class TransformerEncoder(Module):
    r"""TransformerEncoder is a stack of N encoder layers.

    This TransformerEncoder layer implements the original architecture described
    in the `Attention Is All You Need <https://arxiv.org/abs/1706.03762>`_ paper. The
    intent of this layer is as a reference implementation for foundational understanding
    and thus it contains only limited features relative to newer Transformer architectures.
    Given the fast pace of innovation in transformer-like architectures, we recommend
    exploring this `tutorial <https://pytorch.org/tutorials/intermediate/transformer_building_blocks.html>`_
    to build efficient layers from building blocks in core or using higher
    level libraries from the `PyTorch Ecosystem <https://landscape.pytorch.org/>`_.

    .. warning::
        All layers in the TransformerEncoder are initialized with the same parameters.
        It is recommended to manually initialize the layers after creating the TransformerEncoder instance.

    Args:
        encoder_layer: an instance of the TransformerEncoderLayer() class (required).
        num_layers: the number of sub-encoder-layers in the encoder (required).
        norm: the layer normalization component (optional).
        enable_nested_tensor: if True, input will automatically convert to nested tensor
            (and convert back on output). This will improve the overall performance of
            TransformerEncoder when padding rate is high. Default: ``True`` (enabled).

    Examples:
        >>> encoder_layer = nn.TransformerEncoderLayer(d_model=512, nhead=8)
        >>> transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=6)
        >>> src = torch.rand(10, 32, 512)
        >>> out = transformer_encoder(src)
    """

    __constants__ = ["norm"]

    def __init__(
        self,
        encoder_layer: "TransformerEncoderLayer",
        num_layers: int,
    ) -> None:
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers

    def forward(
        self,
        src: Tensor,
        pos: Tensor,
        edge_index: Tensor,
        batch: Tensor,
        atom_spec: Optional[Tensor] = None,
        pe_kwargs=None,
    ) -> Tensor:
        output = src
        attn_weights = None
        # Layer state is local to this forward pass, including during inference.
        prev_pos_encodings = None
        pos_features = None
        for layer_index, mod in enumerate(self.layers):
            output, attn_weights, prev_pos_encodings, pos_features = mod(
                output,
                pos=pos,
                edge_index=edge_index,
                batch = batch,
                atom_spec=atom_spec,
                attn_weights=attn_weights,
                prev_pos_encodings=prev_pos_encodings,
                pos_features=pos_features,
                pe_kwargs=dict(layer_index=layer_index, **(pe_kwargs or {})),
            )

        return output


class TransformerEncoderLayer(Module):
    r"""TransformerEncoderLayer is made up of self-attn and feedforward network.

    This TransformerEncoderLayer implements the original architecture described
    in the `Attention Is All You Need <https://arxiv.org/abs/1706.03762>`_ paper. The
    intent of this layer is as a reference implementation for foundational understanding
    and thus it contains only limited features relative to newer Transformer architectures.
    Given the fast pace of innovation in transformer-like architectures, we recommend
    exploring this `tutorial <https://pytorch.org/tutorials/intermediate/transformer_building_blocks.html>`_
    to build efficient layers from building blocks in core or using higher
    level libraries from the `PyTorch Ecosystem <https://landscape.pytorch.org/>`_.

    TransformerEncoderLayer can handle either traditional torch.tensor inputs,
    or Nested Tensor inputs.  Derived classes are expected to similarly accept
    both input formats.  (Not all combinations of inputs are currently
    supported by TransformerEncoderLayer while Nested Tensor is in prototype
    state.)

    If you are implementing a custom layer, you may derive it either from
    the Module or TransformerEncoderLayer class.  If your custom layer
    supports both torch.Tensors and Nested Tensors inputs, make its
    implementation a derived class of TransformerEncoderLayer. If your custom
    Layer supports only torch.Tensor inputs, derive its implementation from
    Module.

    Args:
        d_model: the number of expected features in the input (required).
        nhead: the number of heads in the multiheadattention models (required).
        dim_feedforward: the dimension of the feedforward network model (default=2048).
        dropout: the dropout value (default=0.1).
        activation: the activation function of the intermediate layer, can be a string
            ("relu" or "gelu") or a unary callable. Default: relu
        layer_norm_eps: the eps value in layer normalization components (default=1e-5).
        batch_first: If ``True``, then the input and output tensors are provided
            as (batch, seq, feature). Default: ``False`` (seq, batch, feature).
        norm_type: ``pre``, ``post``, ``both`` (default), or ``none``. In ``both``,
            attention uses the same LayerNorm before and after the residual
            addition, and the feed-forward block uses Post-LN.
        bias: If set to ``False``, ``Linear`` and ``LayerNorm`` layers will not learn an additive
            bias. Default: ``True``.

    Examples:
        >>> encoder_layer = nn.TransformerEncoderLayer(d_model=512, nhead=8)
        >>> src = torch.rand(10, 32, 512)
        >>> out = encoder_layer(src)

    Alternatively, when ``batch_first`` is ``True``:
        >>> encoder_layer = nn.TransformerEncoderLayer(
        ...     d_model=512, nhead=8, batch_first=True
        ... )
        >>> src = torch.rand(32, 10, 512)
        >>> out = encoder_layer(src)

    Fast path:
        forward() will use a special optimized implementation described in
        `FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness`_ if all of the following
        conditions are met:

        - Either autograd is disabled (using ``torch.inference_mode`` or ``torch.no_grad``) or no tensor
          argument ``requires_grad``
        - training is disabled (using ``.eval()``)
        - batch_first is ``True`` and the input is batched (i.e., ``src.dim() == 3``)
        - activation is one of: ``"relu"``, ``"gelu"``, ``torch.functional.relu``, or ``torch.functional.gelu``
        - at most one of ``src_mask`` and ``src_key_padding_mask`` is passed
        - if src is a `NestedTensor <https://pytorch.org/docs/stable/nested.html>`_, neither ``src_mask``
          nor ``src_key_padding_mask`` is passed
        - the two ``LayerNorm`` instances have a consistent ``eps`` value (this will naturally be the case
          unless the caller has manually modified one without modifying the other)

        If the optimized implementation is in use, a
        `NestedTensor <https://pytorch.org/docs/stable/nested.html>`_ can be
        passed for ``src`` to represent padding more efficiently than using a padding
        mask. In this case, a `NestedTensor <https://pytorch.org/docs/stable/nested.html>`_ will be
        returned, and an additional speedup proportional to the fraction of the input that
        is padding can be expected.

        .. _`FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness`:
         https://arxiv.org/abs/2205.14135

    """

    __constants__ = ["norm_type"]

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: Union[str, Callable[[Tensor], Tensor]] = F.relu,
        layer_norm_eps: float = 1e-5,
        batch_first: bool = False,
        norm_type: str = "both",
        bias: bool = True,
        attn_type: str = "softmax",
        device=None,
        dtype=None,
        position_encoding_params=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        if norm_type not in ("pre", "post", "both", "none"):
            raise ValueError(f"Unknown norm_type {norm_type!r}. Choose pre, post, both or none.")
        self.norm_type = norm_type
        self.self_attn = MultiheadAttention(
            d_model,
            nhead,
            dropout=dropout,
            bias=bias,
            batch_first=batch_first,
            position_encoding_params=position_encoding_params,
            attn_type=attn_type,
            **factory_kwargs,
        )

        # Implementation of Feedforward model
        self.method_ffn = "geglu"
        if self.method_ffn == "ffn":
            self.linear1 = Linear(d_model, dim_feedforward, bias=bias, **factory_kwargs)
            self.dropout = Dropout(dropout)
            self.linear2 = Linear(dim_feedforward, d_model, bias=bias, **factory_kwargs)
        elif self.method_ffn == "geglu":
            self.linear1 = Linear(d_model, dim_feedforward, bias=False, **factory_kwargs)
            self.dropout = Dropout(dropout)
            self.linear2 = Linear(dim_feedforward, d_model, bias=False, **factory_kwargs)
            self.linear_gate = Linear(d_model, dim_feedforward, bias=False)
        else:
            raise NotImplementedError()

        if norm_type == "none":
            self.norm1 = torch.nn.Identity()
            self.norm2 = torch.nn.Identity()
        else:
            self.norm1 = LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs)
            self.norm2 = LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs)
        self.dropout1 = Dropout(dropout)
        self.dropout2 = Dropout(dropout)

        if isinstance(activation, str):
            activation = _get_activation_fn(activation)

        # We can't test self.activation in forward() in TorchScript,
        # so stash some information about it instead.
        if activation is F.relu or isinstance(activation, torch.nn.ReLU):
            self.activation_relu_or_gelu = 1
        elif activation is F.gelu or isinstance(activation, torch.nn.GELU):
            self.activation_relu_or_gelu = 2
        else:
            self.activation_relu_or_gelu = 0
        self.activation = activation

    def __setstate__(self, state):
        super().__setstate__(state)
        if not hasattr(self, "activation"):
            self.activation = F.relu

    def forward(
        self,
        src: Tensor,
        pos: Tensor,
        edge_index: Tensor,
        batch: Tensor,
        atom_spec: Optional[Tensor] = None,
        attn_weights=None,
        prev_pos_encodings = None,
        pos_features = None,
        pe_kwargs=None,
    ):
        r"""Pass the input through the encoder layer.

        Args:
            src: the sequence to the encoder layer (required).
            src_mask: the mask for the src sequence (optional).
            src_key_padding_mask: the mask for the src keys per batch (optional).
            is_causal: If specified, applies a causal mask as ``src mask``.
                Default: ``False``.
                Warning:
                ``is_causal`` provides a hint that ``src_mask`` is the
                causal mask. Providing incorrect hints can result in
                incorrect execution, including forward and backward
                compatibility.

        Shape:
            see the docs in :class:`~torch.nn.Transformer`.
        """

        attn_input = self.norm1(src) if self.norm_type in ("pre", "both") else src
        sa_out, attn_weights, prev_pos_encodings, pos_features = self._sa_block(
            attn_input, edge_index=edge_index, batch=batch,
            pos=pos, atom_spec=atom_spec, attn_weights=attn_weights,
            prev_pos_encodings=prev_pos_encodings, pos_features=pos_features,
            pe_kwargs=pe_kwargs,
        )
        x = src + sa_out
        if self.norm_type == "pre":
            x = x + self._ff_block(self.norm2(x))
        else:
            x = self.norm1(x)
            x = self.norm2(x + self._ff_block(x))

        return x, attn_weights, prev_pos_encodings, pos_features

    # self-attention block
    def _sa_block(
        self,
        x: Tensor,
        edge_index: Tensor,
        batch: Tensor,
        pos: Tensor = None,
        atom_spec: Tensor = None,
        attn_weights=None,
        prev_pos_encodings=None,
        pos_features=None,
        pe_kwargs=None,
    ):
        x, attn_weights, prev_pos_encodings, pos_features = self.self_attn(
            query=x,
            key=x,
            value=x,
            edge_index=edge_index,
            batch=batch,
            pos = pos,
            atom_spec = atom_spec,
            attn_weights=attn_weights,
            prev_pos_encodings = prev_pos_encodings,
            pos_features = pos_features,
            pe_kwargs=pe_kwargs,
        )
        return self.dropout1(x), attn_weights, prev_pos_encodings, pos_features

    # feed forward block
    def _ff_block(self, x: Tensor) -> Tensor:
        if self.method_ffn == "ffn":
            x = self.linear2(self.dropout(self.activation(self.linear1(x))))
            return self.dropout2(x)
        elif self.method_ffn == "geglu":
            x_ff = F.gelu(self.linear1(x)) * self.linear_gate(x)
            x_ff = self.linear2(self.dropout(x_ff))
            return self.dropout2(x_ff)
        else:
            raise NotImplementedError()


def _get_clones(module, N):
    # FIXME: copy.deepcopy() is not defined on nn.module
    return ModuleList([copy.deepcopy(module) for i in range(N)])


def _get_activation_fn(activation: str) -> Callable[[Tensor], Tensor]:
    if activation == "relu":
        return F.relu
    elif activation == "gelu":
        return F.gelu

    raise RuntimeError(f"activation should be relu/gelu, not {activation}")


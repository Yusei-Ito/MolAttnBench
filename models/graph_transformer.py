import torch
from torch import nn
from torch_scatter import scatter_mean

from models import utils
from models.transformer import TransformerEncoderLayer, TransformerEncoder

class GraphTransformer(nn.Module):
    def __init__(self, model_params):
        super(GraphTransformer, self).__init__()
        self.model_params = model_params
        # An older config with a non-default gate must not silently change the model.
        for option in ("value_gating_mode", "final_gating_mode"):
            if model_params.get(option, "no") != "no":
                raise NotImplementedError(f"{option} has been removed. PE gates use position_encoding.method.vector_gating.")

        norm_type = model_params.get("norm_type", "both")
        initialize_feature = model_params["initialize"]["mode"]
        if initialize_feature == "atom_spec":
            self.embeddings = nn.Embedding(
                model_params["max_atomic_num"]+1,
                model_params["d_model"]
            )
        elif initialize_feature == "atom_spec_w_spatial":
            self.init_net = utils.AtomSpecWithSpatialNodeInitialize(
                max_atomic_num=model_params["max_atomic_num"] + 1,
                rbf_dim=model_params["initialize"]["atom_spec_w_spatial"]["rbf_dim"],
                d_max=model_params["initialize"]["atom_spec_w_spatial"]["d_max"],
                s=model_params["initialize"]["atom_spec_w_spatial"]["s"],
                d_model=model_params["d_model"],
                cutoff=model_params["initialize"]["atom_spec_w_spatial"]["cutoff"],
                use_layer_norm=norm_type != "none",
            )
        else:
            raise NotImplementedError()
        print("Initialize mode", initialize_feature)

        self.transformer_layer = TransformerEncoderLayer(
            d_model=model_params["d_model"], nhead=model_params["nhead"],
            dim_feedforward=model_params["dim_feedforward"], dropout=model_params["dropout"],
            layer_norm_eps=model_params["layer_norm_eps"], batch_first=True,
            norm_type=norm_type,
            position_encoding_params = model_params["position_encoding"],
            attn_type=model_params.get("attn_type", "softmax"),
        )
        self.transformer_encoder = TransformerEncoder(
            self.transformer_layer,
            num_layers=model_params["num_layers"]
        )

        print("Attention type:", self.transformer_layer.self_attn.attn_type)
        print("LayerNorm placement:", norm_type)

        print("Attention mode (vector):", model_params["position_encoding"]["method"]["vector_feature"])
        print("Attention mode (scalar):", model_params["position_encoding"]["method"]["scalar_feature"])
        print("Vector Gating:", self.transformer_layer.self_attn.vector_gating_mode)

        self.mlp_out = utils.mlp(
            model_params["mlp_out_channels"],
            model_params["mlp_out_use_bn"],
            model_params["mlp_out_use_dropout"],
            model_params["mlp_out_drop_prob"]
        )

    def forward(self, batch, *, pe_kwargs=None):
        """Pass optional per-batch inputs to every positional encoding."""
        keys = self.model_params["position_encoding"].get("batch_keys", ())
        pe_inputs = dict(pe_kwargs or {})
        for name in keys:
            if name not in pe_inputs:
                pe_inputs[name] = batch[name]

        z = batch["z"] #[N]
        pos = batch["pos"] #[N, 3]
        edge_index = batch["edge_index"] #[2, E]
        batch = batch["batch"] #[N]

        if self.model_params["initialize"]["mode"] == "atom_spec":
            embeddings = self.embeddings(z) #[N, D]
        elif self.model_params["initialize"]["mode"] == "atom_spec_w_spatial":
            embeddings = self.init_net(z, pos.to(torch.float32), edge_index)
        else:
            raise NotImplementedError()

        embeddings = self.transformer_encoder(
            embeddings,
            pos = pos.to(torch.float32), edge_index = edge_index, batch = batch,
            atom_spec=z, pe_kwargs=pe_inputs,
        ) #[N, D]

        if self.model_params["aggregate"] == "mean":
            mean_embeddings = scatter_mean(embeddings, batch, dim=0)
        else:
            raise NotImplementedError()

        return [self.mlp_out(mean_embeddings)]


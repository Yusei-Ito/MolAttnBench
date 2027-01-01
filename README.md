### Revisiting Attention Formulations for Molecular Transformers with Positional Encoding

This repository provides the implementation used for "Revisiting Attention Formulations for Molecular Transformers with Positional Encoding". 

The implementation supports scalar and vector positional encodings injected at three locations:

1. **Inside the softmax**, where positional information modifies attention logits.
2. **Outside the softmax**, where positional information modifies the transmitted value message.
3. **Through an external pathway**, where an additional geometric message is added in parallel with the main attention branch.

It also supports feature-dependent gating of vector positional encodings.

## Citation

Citation information will be added after publication.

## Repository Structure

```text
.
├── configs/
│   └── default.yaml
├── dataloader/
│   ├── datamodule.py
│   ├── molecule3d.py
│   ├── qm9.py
│   ├── rmd17.py
│   └── utils.py
├── docker/
│   └── dockerfile
├── losses/
├── models/
│   ├── attention.py
│   ├── graph_transformer.py
│   ├── modelptl.py
│   ├── scalar_position_encoding_funcs.py
│   ├── transformer.py
│   ├── utils.py
│   └── vector_position_encoding_funcs.py
└── train.py
```

## Setup a Docker Environment

Run these commands from the repository root.

```bash
cd docker
docker build -t main/molecular-transformer:latest -f dockerfile .
docker run --gpus=all --name molecular-transformer --shm-size=2g -v ../:/workspace -it main/molecular-transformer:latest /bin/bash
```

**Note** If `docker run` fails because of the relative path, replace `../` with the absolute path to the cloned repository directory.

## Dataset Preparation

### QM9

The default configuration uses QM9 through `torch_geometric.datasets.QM9`.

The dataset is downloaded and processed automatically under the directory specified by:

```yaml
dataloader_params:
  path_data_root: data_cache/full_QM9_paper_split
```

The default split contains:

- 110,000 training molecules
- 10,000 validation molecules
- all remaining molecules for testing


## Configuration

All experiment settings are controlled through:

```text
configs/default.yaml
```

Important fields include:

```yaml
dataloader_params:
  dataset: qm9
  path_data_root: data_cache/full_QM9_paper_split
  targets: [alpha]
  batch_size: 256
  standardize: true

model_params:
  graph_transformer:
    d_model: 256
    nhead: 8
    num_layers: 8
    dim_feedforward: 1024
    attn_type: "softmax"
    norm_type: "both"
```

### Target standardization

Set `dataloader_params.standardize` to a YAML boolean for QM9, Molecule3D
or rMD17.

- `true` (default) computes the mean and sample standard deviation of each
  target on the training split. All three splits use those values. Constant
  targets use a scale of 1.
- `false` keeps targets in their original units and skips the statistics pass.
  The stored mean and scale are 0 and 1 for each target.

The L1 loss uses the training scale. MAE is always reported in the original
units. Lightning checkpoints store `targets`, `mean` and `std` in
`hyper_parameters`. To recover predictions in the original units, use
`prediction * model.std + model.mean`.

For multiple targets, set the last entry of `mlp_out_channels` to the
number of targets. Output columns follow the order of `targets`.

### Attention and LayerNorm

Edit `model_params.graph_transformer` in `configs/default.yaml`. The two
options apply independently to every encoder layer. For example, use
`attn_type: "silu"` and `norm_type: "pre"` for SiLU attention with Pre-LN.

- `attn_type` selects how each head converts its edge logits into weights.
  `softmax` normalizes over neighbors of the same target atom. `sigmoid` and
  `silu` act on each logit independently, without a sum-to-one constraint.
  This setting is independent of the vector PE gates.
- `norm_type` controls LayerNorm in attention and the feed-forward network (FFN).
  Set `norm_type: "none"` to disable LayerNorm throughout the model, including
  the `atom_spec_w_spatial` initializer.

| `norm_type` | Attention residual | FFN residual |
| --- | --- | --- |
| `pre` | `y = x + Attn(LN1(x))` | `z = y + FFN(LN2(y))` |
| `post` | `y = LN1(x + Attn(x))` | `z = LN2(y + FFN(y))` |
| `both` | `y = LN1(x + Attn(LN1(x)))` | `z = LN2(y + FFN(y))` |
| `none` | `y = x + Attn(x)` | `z = y + FFN(y)` |

If omitted, `attn_type` defaults to `softmax` and `norm_type` to `both`.
In `both` mode, the same `LN1` normalizes the attention input and the result
of its residual addition. The FFN uses Post-LN.
Save both settings with the checkpoint. The three modes with LayerNorm share
parameter names and shapes. The `none` mode has no LayerNorm parameters.

### Positional Encoding Configuration

The attention formulation is specified by:

```yaml
position_encoding:
  method:
    vector_feature: ["rbf", "no", "rbf"]
    vector_gating: ["no", "no", "proj_silu_mul_value"]
    scalar_feature: ["cosine", "no", "cosine"]
```

The entries have the following meanings:

```text
vector_feature: [inside, outside, external]
vector_gating:  [inside, outside, external]
scalar_feature: [inside, outside, external]
```

The inside scalar PE adds `log(clamp(encoding, min=1e-10))` to the logits
before the attention activation. The outside and external scalar PEs scale
the main and external messages, respectively.
Use `"no"` to disable a component. Keep the quotes so YAML reads it as a string.

### Vector gates

Set `position_encoding.method.vector_gating` in the same order as
`vector_feature` (inside, outside, external). A gate multiplies the vector
encoding by the activated projection of its input before splitting into heads.
Unknown gate names raise `NotImplementedError` at model construction.

| YAML name | Input | Activation |
| --- | --- | --- |
| `"no"` | None | None |
| `proj_silu_mul_input` | Edge encoding ψᵢⱼ | SiLU |
| `proj_silu_mul_value` | Source value vⱼ | SiLU |
| `hidden_proj_silu` | Source embedding hⱼ | SiLU |
| `hidden_pair_proj_silu` | (hᵢ + hⱼ) / √2 | SiLU |
| `proj_sigmoid_mul_value` | Source value vⱼ | Sigmoid |

For example, `["no", "no", "proj_silu_mul_value"]` applies the value gate
only to the external encoding.

### Example Formulations

#### No Positional Encoding

```yaml
vector_feature: ["no", "no", "no"]
vector_gating: ["no", "no", "no"]
scalar_feature: ["no", "no", "no"]
```

#### Inside-Softmax Vector Positional Encoding with Inside Scalar Positional Encoding

```yaml
vector_feature: ["rbf", "no", "no"]
vector_gating: ["no", "no", "no"]
scalar_feature: ["cosine", "no", "no"]
```

#### Outside-Softmax Vector Positional Encoding with Inside Scalar Positional Encoding

```yaml
vector_feature: ["no", "rbf", "no"]
vector_gating: ["no", "no", "no"]
scalar_feature: ["cosine", "no", "no"]
```

#### Gated External Vector Positional Encoding with Inside Scalar and Vector Positional Encodings

```yaml
vector_feature: ["rbf", "no", "rbf"]
vector_gating: ["no", "no", "proj_silu_mul_value"]
scalar_feature: ["cosine", "no", "cosine"]
```

### Adding a positional encoding

In `models/vector_position_encoding_funcs.py`, subclass `PositionEncoding` from
`models.utils` and add a name to `VECTOR_ENCODINGS`. For scalar encodings, use
`SCALAR_ENCODINGS` in `models/scalar_position_encoding_funcs.py`. Each slot
and layer has its own module and parameters.

For example, paste this **below** the `VECTOR_ENCODINGS` dictionary to pass
both an edge embedding and a 3D vector per node and channel between layers.

```python
from torch.nn import functional as F
from torch_scatter import scatter_mean


class DirectionalPE(PositionEncoding):
    def __init__(self, d_model):
        super().__init__()
        self.proj = nn.Linear(1, d_model)

    def forward(self, dist, pos, edge_index, pos_features=(), **kwargs):
        i, j = edge_index
        direction = F.normalize(pos[j] - pos[i], dim=-1)[:, None, :]  # [E, 1, 3]
        pe = self.proj(dist[:, None])                              # [E, D]
        if pos_features:
            prev_edge, prev_node = pos_features
            alignment = (prev_node[i] * direction).sum(dim=-1)
            pe = pe + prev_edge + alignment

        pe = torch.tanh(pe)
        node_vec = scatter_mean(pe[..., None] * direction, i, dim=0, dim_size=pos.size(0))
        return pe, pe, node_vec  # attention, next edge state, next node state


VECTOR_ENCODINGS["directional"] = DirectionalPE
```

To try it in the inside slot, replace the following fields under
`model_params.graph_transformer.position_encoding`. Keep the other fields,
including the existing `vector.rbf` settings. Set `d_model` to the model width.

```yaml
method:
  vector_feature: ["directional", "no", "rbf"]
vector:
  directional:
    d_model: 256
```

#### Default inputs to `forward`

`GraphTransformer` passes these keyword arguments to every scalar and vector
PE. Declare the ones you need by name and accept `**kwargs` for the rest.
`N` counts atoms in the batch, `E` counts directed edges, `D` is `d_model`,
`H` is `nhead`, and `d_h = D / H` is the width of one head.

| Argument | Shape or type | Meaning |
| --- | --- | --- |
| `pos` | `[N, 3]` | Atom coordinates in float32. |
| `edge_index` | `[2, E]` | For `i, j = edge_index`, each edge sends a message from source `j` to target `i`. |
| `dist` | `[E]` | Euclidean distance between `pos[i]` and `pos[j]` for each edge. |
| `batch` | `[N]` | Graph ID of each atom. |
| `atom_spec` | `[N]` | Atomic numbers from the input field `z`. |
| `hidden_states` | `[N, D]` | Input to the Q, K and V projections, after input LayerNorm in `pre` and `both`. |
| `query`, `key`, `value` | `[N, H, d_h]` each | Projected node features before attention scaling. Use `query[i]`, `key[j]` and `value[j]` for edge features. |
| `layer_index` | `int` | Zero-based encoder layer index. |
| `prev_attn_weights` | `[E, H, d_h]` or `None` | Previous layer's weighted edge messages, including the external branch, before aggregation. |
| `prev_encoding` | Scalar `[E, 1]` or `[E, H]`, vector `[E, H, d_h]`, initially `None` | Previous layer's encoding in the same slot, as used by attention. |
| `pos_features` | `tuple` | Extra outputs from the same slot in the previous layer, in return order. |

On the first layer, `prev_attn_weights` and `prev_encoding` are `None`, and
`pos_features` is `()`. Each forward pass starts with fresh state.

#### Returning an encoding and passing state to the next layer

- Return a tensor, or a tuple/list `(encoding, *features)`. The first tensor
  feeds attention. Scalar shapes are `[E]`, `[E, 1]` or `[E, H]`. Vector
  shapes are `[E, D]` or `[E, H, d_h]`.
- The next layer receives the remaining items unchanged as `pos_features`.
  Gradients flow through these items. Return them again to keep them for
  another layer. Returning just the encoding resets `pos_features` to `()`.
- For vectors, `prev_encoding` holds the result after gating and splitting
  into heads. To reuse the raw vector, return `pe, pe` and read
  `pos_features[0]` in the next layer. For the inside scalar slot,
  `prev_encoding` holds the log-transformed value added to the logits.
  Outside and external scalar slots keep the original values.

#### Additional inputs

Constructor arguments come from `vector.<name>` or `scalar.<name>` under
`position_encoding`. Supply `d_model` and `nhead` there if your class needs them.

For extra runtime inputs, call `model(batch, pe_kwargs={"edge_attr": edge_attr})`
on a `GraphTransformer`, or set `batch_keys: [edge_attr]` under
`position_encoding` to read that field from each training batch. Explicit
arguments take precedence. Use names distinct from the built-in inputs above.
For example, an encoder can then declare
`def forward(self, dist, edge_attr, pos_features=(), **kwargs):`.

## Training

Edit `configs/default.yaml`, then run the following command from the
repository root (`/workspace` in the container).

```bash
CUDA_VISIBLE_DEVICES=0 python train.py
```

The current entry point directly loads `configs/default.yaml`. To use another configuration file, change the path passed to `main` at the end of `train.py`.

## Dataset Preparation and Targets

Choose a dataset and target in `configs/default.yaml`. The examples below
show only the fields to update. Keep the other settings in the file.
Target names are case-sensitive.

### QM9

QM9 is the default dataset. On the first run, PyTorch Geometric
automatically downloads and processes it under `path_data_root`.
Subsequent runs reuse the cached dataset.

```yaml
dataloader_params:
  dataset: "qm9"
  path_data_root: "data_cache/full_QM9_paper_split"
  targets: ["alpha"]
```

The default split uses 110,000 molecules for training, 10,000 for
validation, and the remaining 10,831 for testing.

**Supported targets**

```text
mu  alpha  homo  lumo  gap  R  ZPVE  U_0  U  H  G  C_v
U_0_atom  U_atom  H_atom  G_atom
```

The paper reports results for five targets. Train a separate model for
each target and set `optimizer_params.lr` to the corresponding maximum
learning rate.

| QM9 targets | Maximum learning rate |
| --- | --- |
| `alpha`, `gap`, `mu` | `0.0003` |
| `U_0_atom`, `ZPVE` | `0.0001` |


### Molecule3D

Download the [Molecule3D raw data](https://drive.google.com/drive/folders/1y-EyoDYMvWZwClc2uvXrM4_hQBtM85BI?usp=sharing)
manually. Extract the files and place them directly in
`<path_data_root>/data/raw/`. With the example configuration below,
the loader expects these seven files:

```text
data_cache/molecule3d/data/raw/
├── properties.csv
├── random_split_inds.json
├── scaffold_split_inds.json
├── combined_mols_0_to_1000000.sdf
├── combined_mols_1000000_to_2000000.sdf
├── combined_mols_2000000_to_3000000.sdf
└── combined_mols_3000000_to_3899647.sdf
```

Use the filenames shown above. The first run processes both splits and
caches them in `<path_data_root>/data/processed/`, so both JSON files
are required even if you train on only one split. Keep `properties.csv`
in the raw directory for subsequent runs.

The example below selects the HOMO–LUMO gap on the random split.
Set `split` to `"scaffold"` for the scaffold split. Increase
`max_atomic_num` from the QM9 default to accommodate heavier elements.

```yaml
dataloader_params:
  dataset: "molecule3d"
  path_data_root: "data_cache/molecule3d"
  targets: ["gap"]
  split: "random"

model_params:
  graph_transformer:
    max_atomic_num: 40
```

**Supported targets**

```text
Dipole_x  Dipole_y  Dipole_z  HOMO  LUMO  gap  Energy
```

For Molecule3D, we trained separate models for the two splits using
`gap` as the target and a maximum learning rate of `0.0003`.

## Outputs

The output directory is determined by:

```yaml
SavePath: results/...
ExpName: ...
```




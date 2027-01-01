import os, json, ast, glob, ssl
import torch
import os.path as osp
import numpy as np
import pandas as pd

from tqdm import tqdm
from rdkit import Chem
from itertools import repeat
from six.moves import urllib
from torch_geometric.data import Data, InMemoryDataset, download_url
from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
from torch_geometric.data.storage import GlobalStorage

from torch.utils.data import DataLoader
from dataloader.utils import target_statistics, validate_standardize


class Molecule3D(InMemoryDataset):
    """
        A `Pytorch Geometric <https://pytorch-geometric.readthedocs.io/en/latest/index.html>`_ data interface for
        datasets used in molecule generation.

        .. note::
            Some datasets may not come with any node labels, like :obj:`moses`.
            Since they don't have any properties in the original data file. The process of the
            dataset can only save the current input property and will load the same  property
            label when the processed dataset is used. You can change the augment :obj:`processed_filename`
            to re-process the dataset with intended property.

        Args:
            root (string, optional): Root directory where the dataset should be saved. (default: :obj:`./`)
            split (string, optional): If :obj:`"train"`, loads the training dataset.
                If :obj:`"val"`, loads the validation dataset.
                If :obj:`"test"`, loads the test dataset. (default: :obj:`"train"`)
            split_mode (string, optional): Mode of split chosen from :obj:`"random"` and :obj:`"scaffold"`.
                (default: :obj:`penalized_logp`)
            transform (callable, optional): A function/transform that takes in an
                :obj:`torch_geometric.data.Data` object and returns a transformed
                version. The data object will be transformed before every access.
                (default: :obj:`None`)
            pre_transform (callable, optional): A function/transform that takes in
                an :obj:`torch_geometric.data.Data` object and returns a
                transformed version. The data object will be transformed before
                being saved to disk. (default: :obj:`None`)
            pre_filter (callable, optional): A function that takes in an
                :obj:`torch_geometric.data.Data` object and returns a boolean
                value, indicating whether the data object should be included in the
                final dataset. (default: :obj:`None`)
        """

    def __init__(self,
                 root,
                 split='train',
                 split_mode='random',
                 transform=None,
                 pre_transform=None,
                 pre_filter=None,
                 ):

        assert split in ['train', 'val', 'test']
        assert split_mode in ['random', 'scaffold']
        self.split_mode = split_mode
        self.root = root
        self.name = 'data'
        self.target_df = pd.read_csv(osp.join(self.raw_dir, 'properties.csv'))
        # if not osp.exists(self.raw_paths[0]):
        #     self.download()
        super(Molecule3D, self).__init__(root, transform, pre_transform, pre_filter)

        # The processed split contains PyG Data objects saved by process().
        path = osp.join(self.processed_dir, '{}_{}.pt'.format(split_mode, split))
        with torch.serialization.safe_globals([Data, DataEdgeAttr, DataTensorAttr, GlobalStorage]):
            self.data = torch.load(path, weights_only=True)

    @property
    def num_node_labels(self):
        if self.data.x is None:
            return 0
        for i in range(self.data.x.size(1)):
            x = self.data.x[:, i:]
            if ((x == 0) | (x == 1)).all() and (x.sum(dim=1) == 1).all():
                return self.data.x.size(1) - i
        return 0

    @property
    def num_node_attributes(self):
        if self.data.x is None:
            return 0
        return self.data.x.size(1) - self.num_node_labels

    @property
    def num_edge_labels(self):
        if self.data.edge_attr is None:
            return 0
        for i in range(self.data.edge_attr.size(1)):
            if self.data.edge_attr[:, i:].sum() == self.data.edge_attr.size(0):
                return self.data.edge_attr.size(1) - i
        return 0

    @property
    def raw_dir(self):
        return osp.join(self.root, self.name, 'raw')

    @property
    def processed_dir(self):
        return osp.join(self.root, self.name, 'processed')

    @property
    def raw_file_names(self):
        name = self.name + '.csv'
        return name

    @property
    def processed_file_names(self):
        return ['random_train.pt', 'random_val.pt', 'random_test.pt',
                'scaffold_train.pt', 'scaffold_val.pt', 'scaffold_test.pt']

    def download(self):
        # print('making raw files:', self.raw_dir)
        # if not osp.exists(self.raw_dir):
        #     os.makedirs(self.raw_dir)
        # url = self.url
        # path = download_url(url, self.raw_dir)
        pass

    def pre_process(self):
        data_list = []
        sdf_paths = [
            osp.join(self.raw_dir, 'combined_mols_0_to_1000000.sdf'),
            osp.join(self.raw_dir, 'combined_mols_1000000_to_2000000.sdf'),
            osp.join(self.raw_dir, 'combined_mols_2000000_to_3000000.sdf'),
            osp.join(self.raw_dir, 'combined_mols_3000000_to_3899647.sdf')
        ]
        suppl_list = [Chem.SDMolSupplier(p, removeHs=False, sanitize=False) for p in sdf_paths]

        abs_idx = -1
        for i, suppl in enumerate(suppl_list):
            for j in tqdm(range(len(suppl)), desc=f'{i + 1}/{len(sdf_paths)}'):
                abs_idx += 1
                mol = suppl[j]
                coords = mol.GetConformer().GetPositions()
                z = [atom.GetAtomicNum() for atom in mol.GetAtoms()]

                coords = torch.tensor(coords)
                z = torch.tensor(z)

                data = Data()
                data.__num_nodes__ = int(z.shape[0])
                data.pos = coords
                data.spec = z
                data_list.append(data)

        return data_list

    def process(self):
        r"""Processes the dataset from raw data file to the :obj:`self.processed_dir` folder.

            If one-hot format is required, the processed data type will include an extra dimension
            of virtual node and edge feature.
        """
        full_list = self.pre_process()

        print('making processed files:', self.processed_dir)
        if not osp.exists(self.processed_dir):
            os.makedirs(self.processed_dir)

        for m, split_mode in enumerate(['random', 'scaffold']):
            ind_path = osp.join(self.raw_dir, '{}_split_inds.json').format(split_mode)
            with open(ind_path, 'r') as f:
                inds = json.load(f)

            for s, split in enumerate(['train', 'valid', 'test']):
                data_list = [self.get_data_prop(full_list, idx, split) for idx in inds[split]]
                #if self.pre_filter is not None:
                #    data_list = [data for data in data_list if self.pre_filter(data)]
                #if self.pre_transform is not None:
                #    data_list = [self.pre_transform(data) for data in data_list]

                torch.save(data_list, self.processed_paths[s + 3 * m])
                #torch.save(self.collate(data_list), self.processed_paths[s + 3 * m])

    def get_data_prop(self, full_list, abs_idx, split):
        data = full_list[abs_idx]
        data.props = torch.FloatTensor(self.target_df.iloc[abs_idx, 1:].values)
        return data

    def __repr__(self):
        return '{}({})'.format(self.name, len(self))

    def get(self, idx):
        return self.data[idx]

    def len(self):
        return len(self.data)

def targetname2idx(target):
    if target == "Dipole_x":
        return 0
    elif target == "Dipole_y":
        return 1
    elif target == "Dipole_z":
        return 2
    elif target == "HOMO":
        return 3
    elif target == "LUMO":
        return 4
    elif target == "gap":
        return 5
    elif target == "Energy":
        return 6
    else:
        raise NotImplementedError()


class Molecule3DDataset():
    def __init__(
        self, path_data_root, targets, batch_size,
        split, cutoff=-1.0, standardize=True,
    ):
        self.standardize = validate_standardize(standardize)
        self.target_indices = torch.tensor([targetname2idx(target) for target in targets])

        self.batch_size = batch_size

        self.trainset = Molecule3D(
            root=path_data_root,
            split="train",
            split_mode=split,
        )
        self.valset = Molecule3D(
            root=path_data_root,
            split="val",
            split_mode=split,
        )
        self.testset = Molecule3D(
            root=path_data_root,
            split="test",
            split_mode=split,
        )

        self.mean, self.std = target_statistics(
            (data["props"][self.target_indices] for data in self.trainset.data),
            len(targets), self.standardize,
        )

        self.cutoff = cutoff
        print("Cutoff:", self.cutoff)

    def get_trainloader(self):
        return DataLoader(self.trainset, batch_size=self.batch_size, shuffle=True, collate_fn=self.molecule3d_collate_fn)

    def get_valloader(self):
        return DataLoader(self.valset, batch_size=self.batch_size, shuffle=False, collate_fn=self.molecule3d_collate_fn)

    def get_testloader(self):
        return DataLoader(self.testset, batch_size=self.batch_size, shuffle=False, collate_fn=self.molecule3d_collate_fn)

    def molecule3d_collate_fn(self, batch):
        out = {}
        device = batch[0].pos.device

        out["pos"] = torch.cat([d.pos for d in batch], dim=0)  # [sumN, 3]
        out["z"]   = torch.cat([d.spec for d in batch], dim=0)  # [sumN] or [sumN,1]

        ys = []
        for d in batch:
            y = d.props
            ys.append(y)
        out["y"] = torch.stack(ys, dim=0)[:, self.target_indices]  # [B, T]
        if self.standardize:
            out["y"] = (out["y"] - self.mean) / self.std

        num_nodes_list = [d.num_nodes for d in batch]
        out["batch"] = torch.repeat_interleave(
            torch.arange(len(batch), device=device),
            torch.tensor(num_nodes_list, device=device),
        )  # [sumN]

        src_all, dst_all = [], []
        offset = 0
        for n in num_nodes_list:
            if n <= 0:
                continue
            idx = torch.arange(offset, offset + n, device=device, dtype=torch.long)

            src = idx.repeat_interleave(n)  # [n*n]
            dst = idx.repeat(n)             # [n*n]

            src_all.append(src)
            dst_all.append(dst)
            offset += n

        out["edge_index"] = torch.stack(
            [torch.cat(src_all, dim=0), torch.cat(dst_all, dim=0)],
            dim=0
        )

        if self.cutoff > 0:
            dist = torch.linalg.norm(
                out["pos"][out["edge_index"][0]] - out["pos"][out["edge_index"][1]],
                dim=-1
            )
            out["edge_index"] = out["edge_index"][:, dist < self.cutoff]

        return out

from torch_geometric.datasets import QM9
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
import torch
import pickle
from dataloader.utils import get_id_train_val_test, target_statistics, validate_standardize

def targetname2idx(target):
    """
    +--------+----------------------------------+-----------------------------------------------------------------------------------+---------------------------------------------+
    | Target | Property                         | Description                                                                       | Unit                                        |
    +========+==================================+===================================================================================+=============================================+
    | 0      | :math:`\mu`                      | Dipole moment                                                                     | :math:`\textrm{D}`                          |
    +--------+----------------------------------+-----------------------------------------------------------------------------------+---------------------------------------------+
    | 1      | :math:`\alpha`                   | Isotropic polarizability                                                          | :math:`{a_0}^3`                             |
    +--------+----------------------------------+-----------------------------------------------------------------------------------+---------------------------------------------+
    | 2      | :math:`\epsilon_{\textrm{HOMO}}` | Highest occupied molecular orbital energy                                         | :math:`\textrm{eV}`                         |
    +--------+----------------------------------+-----------------------------------------------------------------------------------+---------------------------------------------+
    | 3      | :math:`\epsilon_{\textrm{LUMO}}` | Lowest unoccupied molecular orbital energy                                        | :math:`\textrm{eV}`                         |
    +--------+----------------------------------+-----------------------------------------------------------------------------------+---------------------------------------------+
    | 4      | :math:`\Delta \epsilon`          | Gap between :math:`\epsilon_{\textrm{HOMO}}` and :math:`\epsilon_{\textrm{LUMO}}` | :math:`\textrm{eV}`                         |
    +--------+----------------------------------+-----------------------------------------------------------------------------------+---------------------------------------------+
    | 5      | :math:`\langle R^2 \rangle`      | Electronic spatial extent                                                         | :math:`{a_0}^2`                             |
    +--------+----------------------------------+-----------------------------------------------------------------------------------+---------------------------------------------+
    | 6      | :math:`\textrm{ZPVE}`            | Zero point vibrational energy                                                     | :math:`\textrm{eV}`                         |
    +--------+----------------------------------+-----------------------------------------------------------------------------------+---------------------------------------------+
    | 7      | :math:`U_0`                      | Internal energy at 0K                                                             | :math:`\textrm{eV}`                         |
    +--------+----------------------------------+-----------------------------------------------------------------------------------+---------------------------------------------+
    | 8      | :math:`U`                        | Internal energy at 298.15K                                                        | :math:`\textrm{eV}`                         |
    +--------+----------------------------------+-----------------------------------------------------------------------------------+---------------------------------------------+
    | 9      | :math:`H`                        | Enthalpy at 298.15K                                                               | :math:`\textrm{eV}`                         |
    +--------+----------------------------------+-----------------------------------------------------------------------------------+---------------------------------------------+
    | 10     | :math:`G`                        | Free energy at 298.15K                                                            | :math:`\textrm{eV}`                         |
    +--------+----------------------------------+-----------------------------------------------------------------------------------+---------------------------------------------+
    | 11     | :math:`c_{\textrm{v}}`           | Heat capavity at 298.15K                                                          | :math:`\frac{\textrm{cal}}{\textrm{mol K}}` |
    +--------+----------------------------------+-----------------------------------------------------------------------------------+---------------------------------------------+
    | 12     | :math:`U_0^{\textrm{ATOM}}`      | Atomization energy at 0K                                                          | :math:`\textrm{eV}`                         |
    +--------+----------------------------------+-----------------------------------------------------------------------------------+---------------------------------------------+
    | 13     | :math:`U^{\textrm{ATOM}}`        | Atomization energy at 298.15K                                                     | :math:`\textrm{eV}`                         |
    +--------+----------------------------------+-----------------------------------------------------------------------------------+---------------------------------------------+
    | 14     | :math:`H^{\textrm{ATOM}}`        | Atomization enthalpy at 298.15K                                                   | :math:`\textrm{eV}`                         |
    +--------+----------------------------------+-----------------------------------------------------------------------------------+---------------------------------------------+
    | 15     | :math:`G^{\textrm{ATOM}}`        | Atomization free energy at 298.15K                                                | :math:`\textrm{eV}`                         |
    +--------+----------------------------------+-----------------------------------------------------------------------------------+---------------------------------------------+
    | 16     | :math:`A`                        | Rotational constant                                                               | :math:`\textrm{GHz}`                        |
    +--------+----------------------------------+-----------------------------------------------------------------------------------+---------------------------------------------+
    | 17     | :math:`B`                        | Rotational constant                                                               | :math:`\textrm{GHz}`                        |
    +--------+----------------------------------+-----------------------------------------------------------------------------------+---------------------------------------------+
    | 18     | :math:`C`                        | Rotational constant                                                               | :math:`\textrm{GHz}`                        |
    +--------+----------------------------------+-----------------------------------------------------------------------------------+---------------------------------------------+
    """
    if target == "mu":
        return 0
    elif target == "alpha":
        return 1
    elif target == "homo":
        return 2
    elif target == "lumo":
        return 3
    elif target == "gap":
        return 4
    elif target == "R":
        return 5
    elif target == "ZPVE":
        return 6
    elif target == "U_0":
        return 7
    elif target == "U":
        return 8
    elif target == "H":
        return 9
    elif target == "G":
        return 10
    elif target == "C_v":
        return 11
    elif target == "U_0_atom":
        return 12
    elif target == "U_atom":
        return 13
    elif target == "H_atom":
        return 14
    elif target == "G_atom":
        return 15
    else:
        raise NotImplementedError()

class QM9Dataset():
    def __init__(
        self, path_data_root, targets, batch_size,
        split_seed=1, predefined_split=None,
        standardize=True, cutoff=-1.0,
    ):
        self.standardize = validate_standardize(standardize)
        self.target_indices = torch.tensor([targetname2idx(target) for target in targets])
        self.batch_size = batch_size
        dataset = QM9(root=path_data_root)

        if predefined_split == "no":
            id_train, id_val, id_test = get_id_train_val_test(
                total_size = len(dataset),
                n_train = 110000,
                n_val = 10000,
                n_test = len(dataset) - 110000 - 10000,
                split_seed=split_seed
            )
        else:
            indices = pickle.load(open(predefined_split, 'rb'))
            id_train = indices["id_train"]
            id_val = indices["id_val"]
            id_test = indices["id_test"]

        self.trainset = torch.utils.data.Subset(dataset, id_train)
        self.valset = torch.utils.data.Subset(dataset, id_val)
        self.testset = torch.utils.data.Subset(dataset, id_test)

        self.mean, self.std = target_statistics(
            (data["y"].reshape(-1)[self.target_indices] for data in self.trainset),
            len(targets), self.standardize,
        )

        self.cutoff = cutoff
        print("Cutoff:", self.cutoff)

    def get_trainloader(self):
        return DataLoader(self.trainset, batch_size=self.batch_size, shuffle=True, collate_fn=self.qm9_collate_fn)

    def get_valloader(self):
        return DataLoader(self.valset, batch_size=self.batch_size, shuffle=False, collate_fn=self.qm9_collate_fn)

    def get_testloader(self):
        return DataLoader(self.testset, batch_size=self.batch_size, shuffle=False, collate_fn=self.qm9_collate_fn)

    def qm9_collate_fn(self, batch):
        out = {}
        device = batch[0].pos.device

        out["pos"] = torch.cat([d.pos for d in batch], dim=0)  # [sumN, 3]
        out["z"]   = torch.cat([d.z   for d in batch], dim=0)  # [sumN] or [sumN,1]

        ys = []
        for d in batch:
            y = d.y
            if y.dim() == 2 and y.size(0) == 1:  # [1, T] -> [T]
                y = y.squeeze(0)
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

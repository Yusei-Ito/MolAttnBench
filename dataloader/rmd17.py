from torch.utils.data import DataLoader, Dataset
import torch
import numpy as np
import pandas as pd
from dataloader.utils import target_statistics, validate_standardize


class MyDatasets(Dataset):
    def __init__(self, path_data_root, target):
        self.npz_path = path_data_root + "/npz_data/rmd17_" + str(target) + ".npz"
        with np.load(self.npz_path) as data:
            self.data = {
                "nuclear_charges": torch.tensor(data["nuclear_charges"]),
                "coords": torch.tensor(data["coords"]),
                "energies": torch.tensor(data["energies"]),
            }
        self.datanum = self.data["coords"].shape[0]

    def __len__(self):
        return self.datanum

    def __getitem__(self, idx):
        return {
            "z": self.data["nuclear_charges"].clone(),
            "pos": self.data["coords"][idx].clone(),
            "y": self.data["energies"][idx].clone(),
        }


class MD17Dataset():
    def __init__(
        self, path_data_root, target, batch_size,
        cutoff=-1.0, standardize=True,
    ):
        self.standardize = validate_standardize(standardize)
        self.split_path = path_data_root + "/splits/index_train_01.csv"
        self.batch_size = batch_size
        dataset = MyDatasets(path_data_root, target)

        split = torch.tensor(pd.read_csv(self.split_path, header=None).values[:, 0])
        split = split[torch.randperm(split.shape[0])]
        id_train = split[:950]
        id_val = split[950:]

        all_ids = torch.arange(100000)
        used = torch.cat([id_train, id_val])
        id_test = all_ids[~torch.isin(all_ids, used)]
        

        self.trainset = torch.utils.data.Subset(dataset, id_train)
        self.valset = torch.utils.data.Subset(dataset, id_val)
        self.testset = torch.utils.data.Subset(dataset, id_test)

        print("Train:", len(self.trainset))
        print("Val:", len(self.valset))
        print("Test:", len(self.testset))

        self.mean, self.std = target_statistics(
            (data["y"] for data in self.trainset), 1, self.standardize,
        )

        self.cutoff = cutoff
        print("Cutoff:", self.cutoff)

    def get_trainloader(self):
        return DataLoader(self.trainset, batch_size=self.batch_size, shuffle=True, collate_fn=self.md17_collate_fn)

    def get_valloader(self):
        return DataLoader(self.valset, batch_size=self.batch_size, shuffle=False, collate_fn=self.md17_collate_fn)

    def get_testloader(self):
        return DataLoader(self.testset, batch_size=256, shuffle=False, collate_fn=self.md17_collate_fn)

    def md17_collate_fn(self, batch):
        out = {}
        device = batch[0]["pos"].device

        out["pos"] = torch.cat([d["pos"] for d in batch], dim=0)  # [sumN, 3]
        out["z"]   = torch.cat([d["z"]   for d in batch], dim=0).to(torch.long)  # [sumN] or [sumN,1]
        out["y"] = torch.tensor([d["y"] for d in batch]).unsqueeze(-1)  # [B, T]

        if self.standardize:
            out["y"] = (out["y"] - self.mean) / self.std

        num_nodes_list = [d["pos"].shape[0] for d in batch]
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

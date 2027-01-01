from dataloader import qm9

class DataModule():
    def __init__(self, dataloader_params):
        self.dataloader_params = dataloader_params
        standardize = dataloader_params.get("standardize", True)

        if dataloader_params["dataset"] == "qm9":
            self.dataset = qm9.QM9Dataset(
                path_data_root = self.dataloader_params["path_data_root"],
                targets = self.dataloader_params["targets"],
                batch_size = self.dataloader_params["batch_size"],
                predefined_split= self.dataloader_params["predefined_split"],
                standardize=standardize,
                cutoff = self.dataloader_params.get("cutoff", -1.0),
            )
            print("Target:", self.dataloader_params["targets"])
        elif dataloader_params["dataset"] == "molecule3d":
            from dataloader import molecule3d
            self.dataset = molecule3d.Molecule3DDataset(
                path_data_root = self.dataloader_params["path_data_root"],
                targets = self.dataloader_params["targets"],
                batch_size = self.dataloader_params["batch_size"],
                split = self.dataloader_params["split"],
                standardize=standardize,
                cutoff=self.dataloader_params.get("cutoff", -1.0),
            )
        elif dataloader_params["dataset"] == "rmd17":
            from dataloader import rmd17
            self.dataset = rmd17.MD17Dataset(
                path_data_root = self.dataloader_params["path_data_root"],
                target = self.dataloader_params["targets"],
                batch_size = self.dataloader_params["batch_size"],
                standardize=standardize,
            )
        else:
            raise NotImplementedError()

    def get_trainloader(self):
        return self.dataset.get_trainloader()

    def get_valloader(self):
        return self.dataset.get_valloader()

    def get_testloader(self):
        return self.dataset.get_testloader()

    def get_n_train_samples(self):
        return len(self.dataset.trainset)

    def get_n_val_samples(self):
        return len(self.dataset.valset)

    def get_n_test_samples(self):
        return len(self.dataset.testset)

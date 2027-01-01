import os
os.environ['KMP_DUPLICATE_LIB_OK']='True'
import yaml
import pytorch_lightning as ptl
import glob
import shutil
from pytorch_lightning import loggers
from pytorch_lightning.callbacks import ModelCheckpoint
import torch
from models.modelptl import ModelPTL
from dataloader.datamodule import DataModule


def main(config_path):
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    torch.set_num_threads(1)
    save_path = cfg["SavePath"]
    name = cfg["ExpName"]
    os.makedirs(save_path, exist_ok=True)
    os.makedirs(save_path + "/" + name, exist_ok=True)
    logger = loggers.TensorBoardLogger(
        save_path, name=name, default_hp_metric=False)

    ckpt_dir = logger.log_dir + '/model_checkpoint'
    checkpoint_callback = ModelCheckpoint(
        save_top_k=1,
        monitor=cfg["trainer_params"]["monitor"],
        mode=cfg["trainer_params"]["monitor_mode"],
        dirpath=ckpt_dir
    )

    shutil.copyfile(config_path, save_path + "/" + name + "/config_use.yaml")

    dataloader_params = cfg["dataloader_params"]
    model_params = cfg["model_params"]
    optimizer_params = cfg["optimizer_params"]
    loss_params = cfg["loss_params"]

    datamodule = DataModule(dataloader_params)

    train_dataloader = datamodule.get_trainloader()
    val_dataloader = datamodule.get_valloader()
    test_dataloader = datamodule.get_testloader()

    print("train: ", datamodule.get_n_train_samples())
    print("val: ", datamodule.get_n_val_samples())
    print("test: ", datamodule.get_n_test_samples())

    steps_per_epoch = len(train_dataloader)
    optimizer_params["warmup_steps"] = optimizer_params["warmup_epochs"] * steps_per_epoch
    optimizer_params["max_steps"] = cfg["trainer_params"]["max_epochs"] * steps_per_epoch
    optimizer_params["max_epochs"] = cfg["trainer_params"]["max_epochs"]

    modelptl = ModelPTL(
        model_params,
        optimizer_params,
        loss_params,
        path_of_save_folder=cfg["SavePath"] + "/" + name,
        targets = dataloader_params["targets"],
        mean = datamodule.dataset.mean,
        std = datamodule.dataset.std
    )

    param_num = sum([p.nelement() for p in modelptl.model.parameters()])
    print(f"Whole: {param_num}, {param_num * 4 / 1024 ** 2} MB")

    if True: #To initialize the scale parameters for ddp
        with torch.no_grad():
            modelptl.train()
            dat = next(iter(train_dataloader))
            dat_cuda = {}
            for key in dat.keys():
                dat_cuda[key] = dat[key].to("cuda:0")
            modelptl.to("cuda:0").forward(dat_cuda)
            modelptl.cpu()

    pretrain_cfg = cfg.get("pretrain", None)
    if pretrain_cfg is not None:
        weights = pretrain_cfg.get("weights", "no")
        if weights != "no":
            print("Use pre-trained weight", weights)
            modelptl = ModelPTL.load_from_checkpoint(
                weights,
                model_params=model_params,
                optimizer_params=optimizer_params,
                loss_params=loss_params,
                path_of_save_folder=cfg["SavePath"] + "/" + name,
                targets=dataloader_params["targets"],
                mean=datamodule.dataset.mean,
                std=datamodule.dataset.std,
                strict = False
            )

            if pretrain_cfg.get("freeze_except", None) is not None:
                modelptl.freeze_except(pretrain_cfg["freeze_except"])

    trainer = ptl.Trainer(
        accelerator = cfg["trainer_params"]["accelerator"],
        devices = cfg["trainer_params"]["devices"],
        max_epochs = cfg["trainer_params"]["max_epochs"],
        logger = logger,
        callbacks=[checkpoint_callback],
        num_sanity_val_steps=0,
    )

    trainer.fit(
        modelptl,
        train_dataloaders=train_dataloader,
        val_dataloaders=val_dataloader)

    trainer.save_checkpoint(ckpt_dir + '/last.ckpt')

    best_model = ModelPTL.load_from_checkpoint(
        checkpoint_callback.best_model_path,
        model_params = model_params,
        optimizer_params = optimizer_params,
        loss_params = loss_params,
        path_of_save_folder=cfg["SavePath"] + "/" + name,
    )

    modelptl.model = best_model.model

    trainer.test(model=modelptl, dataloaders=test_dataloader)
    trainer.save_checkpoint(ckpt_dir + '/best.ckpt')

    modelptl.enable_average_model()
    trainer.test(model=modelptl, dataloaders=test_dataloader)

if __name__ == "__main__":
    print(torch.cuda.is_available())
    main("configs/default.yaml")


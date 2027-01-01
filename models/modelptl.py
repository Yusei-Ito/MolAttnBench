import torch
from torch.optim import lr_scheduler
import pytorch_lightning as ptl
import math
from losses import losses
from models import graph_transformer
from torch.optim import swa_utils
from typing import Union, List


class ModelPTL(ptl.LightningModule):
    def __init__(self, model_params, optimizer_params, loss_params, path_of_save_folder, targets, mean=None, std=None):
        super(ModelPTL, self).__init__()
        if model_params["mode"] == "graph_transformer":
            model_params = model_params["graph_transformer"]
            self.model = graph_transformer.GraphTransformer(model_params)
            self.model_params = model_params
        else:
            raise NotImplementedError()

        self.swa_epochs = optimizer_params.get("swa_epochs", 0)
        if self.swa_epochs > 0:
            self.swa_model = swa_utils.AveragedModel(self.model)
        else:
            self.swa_model = None
        self.use_average_model = False

        self.optimizer_params = optimizer_params
        self.training_step_outputs = []
        self.validation_step_outputs = []
        self.test_step_outputs = []
        self.path_of_save_folder = path_of_save_folder
        if path_of_save_folder is not None:
            self.save_for_ckpt = path_of_save_folder + "/version_0/model_checkpoint"
        self.epoch_now = 0

        if isinstance(targets, List):
            self.targets = targets
        else:
            self.targets = [targets]
        n_targets = len(self.targets)
        mean = torch.zeros(n_targets) if mean is None else torch.as_tensor(mean).reshape(-1)
        std = torch.ones(n_targets) if std is None else torch.as_tensor(std).reshape(-1)
        if mean.numel() != n_targets or std.numel() != n_targets:
            raise ValueError("Expected one mean and standard deviation per target.")

        # Save the target order and statistics together. Fine-tuning can override
        # them with the new training set's values when loading the checkpoint.
        self.save_hyperparameters("targets", "mean", "std", logger=False)
        self.register_buffer("mean", mean, persistent=False)
        self.register_buffer("std", std, persistent=False)

        self.this_epoch=0

        self.l1_loss = losses.get_loss_fn(loss_params)
        self.automatic_optimization = False

    def enable_average_model(self):
        if self.swa_model is not None:
            self.use_average_model = True
            return True
        else:
            return False

    def disable_average_model(self):
        self.use_average_model = False

    def forward(self, batch_data):
        target = batch_data["y"]
        model = self.swa_model if self.use_average_model and self.swa_model is not None else self.model
        model_output = model(batch_data)[0]
        if model_output.shape != target.shape:
            raise ValueError("The last mlp_out_channels entry must match the number of targets.")

        retval = {
            "loss": self.l1_loss(model_output, target),
            "seen": target.shape[0],
        }

        for i, target_name in enumerate(self.targets):
            retval["mae_" + target_name] = torch.mean((model_output[:, i] - target[:, i]).abs() * self.std[i])

        return retval

    def training_step(self, batch_data, batch_nb):
        opt = self.optimizers()

        if self.optimizer_params["mode"] == "warmup_then_plateau":
            if self.this_epoch < self.optimizer_params["warmup_epochs"]:
                sch, _ = self.lr_schedulers()
            else:
                sch = None
        else:
            sch = self.lr_schedulers()

        opt.zero_grad()
        retval = self.forward(batch_data)
        self.manual_backward(retval["loss"])

        if self.optimizer_params["use_grad_norm_crip"]:
            total_norm = torch.nn.utils.clip_grad.clip_grad_norm_(
                self.model.parameters(), self.optimizer_params["grad_norm_clip_value"])
            retval["train_total_norm"] = total_norm

        opt.step()

        swa_enabled = self.swa_epochs + self.current_epoch >= self.optimizer_params["max_epochs"]
        if swa_enabled:
            self.swa_model.update_parameters(self.model)

        if not swa_enabled and sch is not None:
            sch.step()

        self.training_step_outputs.append(retval)
        return retval

    def on_train_epoch_end(self):
        outputs = self.training_step_outputs
        losses = losses_aggregation(outputs)
        for k, v in losses.items():
            self.log(k, v)
        if self.this_epoch % 10 == 0 and self.this_epoch != 0 and False:
            import glob
            import shutil
            ckpt_path = glob.glob(self.save_for_ckpt + "/epoch*.ckpt")
            shutil.copy(ckpt_path[0], self.save_for_ckpt + "/best_epoch_" + str(self.this_epoch) + ".ckpt")
        self.this_epoch += 1
        self.training_step_outputs.clear()

    def validation_step(self, batch_data, batch_nb):
        retval = self.forward(batch_data)

        self.validation_step_outputs.append(retval)
        return retval

    def on_validation_epoch_end(self):
        outputs = self.validation_step_outputs
        losses = losses_aggregation(outputs)

        if self.use_average_model and self.swa_model is not None:
            for k, v in losses.items():
                self.log("val-swa_" + k, v)
        else:
            for k, v in losses.items():
                self.log("val_" + k, v)
        this_lr = self.optimizers().param_groups[0]["lr"]
        print(this_lr)

        if self.optimizer_params["mode"] == "warmup_then_plateau" and self.this_epoch >= self.optimizer_params["warmup_epochs"]:
            _, sch = self.lr_schedulers()
            sch.step(losses["loss"])

        self.log("Lr", this_lr)
        self.validation_step_outputs.clear()

    def test_step(self, batch_data, batch_nb):
        retval = self.forward(batch_data)

        self.test_step_outputs.append(retval)
        return retval

    def on_test_epoch_end(self):
        outputs = self.test_step_outputs
        losses = losses_aggregation(outputs)
        if self.use_average_model and self.swa_model is not None:
            for k, v in losses.items():
                self.log("test-swa_" + k, v)
        else:
            for k, v in losses.items():
                self.log("test_" + k, v)
        self.test_step_outputs.clear()

    def configure_optimizers(self):
        if self.optimizer_params["mode"] == "cos_anneal":
            warmup_epoch = self.optimizer_params["warmup_steps"]
            eta_min_linear = self.optimizer_params["eta_min_linear"]
            eta_min_cos = self.optimizer_params["eta_min_cos"]
            max_epoch = self.optimizer_params["max_steps"]
            lr = self.optimizer_params["lr"]
            f = lambda t: max(t / (warmup_epoch), eta_min_linear / lr) if t < warmup_epoch else max(
                (1 + math.cos(math.pi * (t - warmup_epoch) / (max_epoch - warmup_epoch))) / 2, eta_min_cos / lr)
        elif self.optimizer_params["mode"] == "constant_w_warmup":
            warmup_epoch = self.optimizer_params["warmup_steps"]
            eta_min_linear = self.optimizer_params["eta_min_linear"]
            lr = self.optimizer_params["lr"]
            f = lambda t: max(t / (warmup_epoch), eta_min_linear / lr) if t < warmup_epoch else 1.0
        else:
            lr = self.optimizer_params["lr"]

        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.parameters()), lr=lr,
            betas=(self.optimizer_params["adam_beta1"], self.optimizer_params["adam_beta2"]),
            eps=float(self.optimizer_params["adam_eps"]))

        if self.optimizer_params["mode"] in ["cos_anneal", "constant_w_warmup"]:
            sch = lr_scheduler.LambdaLR(optimizer, lambda t: f(t))
            return [[optimizer], [sch]]
        elif self.optimizer_params["mode"] == "warmup_then_plateau":
            warmup_steps = self.optimizer_params["warmup_steps"]
            eta_min_linear = self.optimizer_params.get("eta_min_linear", 0.0)

            warmup_f = lambda t: max(t / warmup_steps, eta_min_linear / lr) if t < warmup_steps else 1.0
            warmup_sch = lr_scheduler.LambdaLR(optimizer, lambda t: warmup_f(t))

            plateau_sch = lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=self.optimizer_params["decay_factor"],
                patience=self.optimizer_params["patience"],
            )
            return [[optimizer], [warmup_sch, plateau_sch]]
        else:
            raise NotImplementedError()

    def freeze_except(self, trainable_layer_names: Union[str, List[str]]):
        if isinstance(trainable_layer_names, str):
            trainable_layer_names = [trainable_layer_names]

        for name, param in self.named_parameters():
            if any(key in name for key in trainable_layer_names):
                param.requires_grad = True
                print("Active", name)
            else:
                param.requires_grad = False

    def freeze_only(self, freeze_layer_names):
        if isinstance(freeze_layer_names, str):
            freeze_layer_names = [freeze_layer_names]

        for name, param in self.named_parameters():
            frozen = any(key in name for key in freeze_layer_names)
            param.requires_grad = not frozen
            if frozen:
                print("Freeze", name)

def losses_aggregation(losses):
    agg_losses = {k: 0.0 for k in losses[0].keys()}
    for l in losses:
        print(l.items())
        for k, v in l.items():
            if (k == "seen"):
                agg_losses[k] += float(v)
            else:
                agg_losses[k] += float(v) * float(l["seen"])
    for k, v in agg_losses.items():
        if (k != "seen"):
            agg_losses[k] = agg_losses[k] / agg_losses["seen"]

    return agg_losses

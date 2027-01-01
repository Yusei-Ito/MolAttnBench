from torch import nn

def get_loss_fn(loss_params):
    if loss_params["mode"] == "l1":
        return nn.L1Loss()
    else:
        raise NotImplementedError()
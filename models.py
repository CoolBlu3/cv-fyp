"""Model definitions shared by training and evaluation.

Both models have ImageNet-pretrained encoders of almost the same size
(U-Net ResNet34: 24.4M parameters, SegFormer MiT-B2: 24.7M) and output a
full-resolution 1-channel crack logit map. Both take the same ImageNet-normalised
input (see CrackDataset), so the data pipeline is identical.

Everything in training is shared except the optimiser settings, which follow
each architecture's standard recipe (DECISIONS B-section, SegFormer entry):
  U-Net:     Adam,  lr 2e-4, weight decay 1e-4, no warm-up (the fixed baseline)
  SegFormer: AdamW, lr 6e-5, weight decay 0.01, 1 epoch linear warm-up
             (Xie et al. 2021)
"""
import segmentation_models_pytorch as smp
import torch

MODEL_CHOICES = ("unet", "segformer")

# batch_size x accum_steps = effective batch of 32 for both models. SegFormer at
# batch 32 needs ~35 GB on the training Mac (39 GB) and swaps, so it processes
# 2 batches of 16 per weight update (gradient accumulation, DECISIONS B8).
RECIPES = {
    "unet":      {"optimizer": "adam",  "lr": 2e-4, "weight_decay": 1e-4, "warmup_epochs": 0,
                  "batch_size": 32, "accum_steps": 1},
    "segformer": {"optimizer": "adamw", "lr": 6e-5, "weight_decay": 1e-2, "warmup_epochs": 1,
                  "batch_size": 16, "accum_steps": 2},
}


class _ContiguousGrad(torch.autograd.Function):
    """Identity in the forward pass; makes the gradient contiguous in memory on
    the way back. Changes memory layout only, never values."""

    @staticmethod
    def forward(ctx, x):
        return x.clone()

    @staticmethod
    def backward(ctx, grad):
        return grad.contiguous()


def _fix_segformer_mps_backward(model):
    """Works around a PyTorch MPS (Apple GPU) bug in SegFormer training.

    On MPS, the backward pass of the decoder's fuse BatchNorm fails with
    "view size is not compatible with input tensor's size and stride" because
    it receives non-contiguous tensors. Making its input and the gradients
    around it contiguous fixes it. Checked (14 Dec 2026, torch 2.13): gradients
    with and without the fix agree to ~4e-7 on CPU, and MPS matches CPU to ~8e-7.
    """
    bn = model.decoder.fuse_stage[1]
    bn.register_forward_pre_hook(
        lambda module, inputs: (_ContiguousGrad.apply(inputs[0].contiguous()),))
    bn.register_forward_hook(lambda module, inputs, output: _ContiguousGrad.apply(output))


def build_model(name="unet", encoder_weights="imagenet"):
    """encoder_weights: 'imagenet', or None for random init / loading a checkpoint."""
    if name == "unet":
        return smp.Unet(encoder_name="resnet34", encoder_weights=encoder_weights,
                        in_channels=3, classes=1)
    if name == "segformer":
        model = smp.Segformer(encoder_name="mit_b2", encoder_weights=encoder_weights,
                              in_channels=3, classes=1)
        _fix_segformer_mps_backward(model)
        return model
    raise ValueError(f"Unknown model {name!r}; choose from {MODEL_CHOICES}")


def build_optimizer(name, params, lr, weight_decay):
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unknown optimizer {name!r}")


def model_name_of_run(config):
    """Model type recorded in a run's config.json (runs before SegFormer are U-Net)."""
    return config.get("model", "unet")

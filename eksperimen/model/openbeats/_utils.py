"""Bagian dari ESPnet espnet2/beats/utils.py (Apache License 2.0) yang dipakai encoder.py, plus safe_torch_load sederhana."""
import torch
import torch.nn as nn

DEFAULT_FBANK_MEAN = 15.29130
DEFAULT_FBANK_STD = 5.90532


def make_pad_mask(lengths: torch.Tensor, maxlen: int = None) -> torch.Tensor:
    """Linear-memory pad mask. (B, maxlen) bool, True at padded positions.

    Replaces espnet2.legacy ...nets_utils.make_pad_mask, whose default ONNX
    traceable path materialises an O(maxlen^2) helper that OOMs on long
    raw-waveform lengths (10 s @ 16 kHz → ~25 GB).
    """
    if maxlen is None:
        maxlen = int(lengths.max())
    seq_range = torch.arange(maxlen, device=lengths.device).unsqueeze(0)
    return seq_range >= lengths.unsqueeze(1)


@torch.no_grad()
def forward_padding_mask_conv(
    padding_mask: torch.Tensor,
    n_dim: int,
    conv_module: nn.Module,
):
    """Forward padding mask.

    To be applied after features are passed through conv module
    or after converting to spectrogram, for consistency.
    padding_mask: BT
    n_dim: number of dimensions before the transformation was applied to features.
        When applying after fbank computation set this to a non-positive value.
    conv_module: conv module applied to features,
        the channel dimension must be 1.
    """
    assert padding_mask.dim() == 2
    if n_dim >= 1:
        padding_mask = padding_mask.unsqueeze(-1).repeat(1, 1, n_dim)  # btn
    padding_mask = padding_mask.unsqueeze(1)  # b1tn or b1t, depending on n_dim
    dtype_ = next(conv_module.parameters()).dtype
    padding_mask = conv_module(padding_mask.to(dtype_))
    padding_mask = padding_mask != 0
    padding_mask = (
        padding_mask.view(padding_mask.shape[0], padding_mask.shape[1], -1)
        .squeeze(-2)
        .contiguous()
    )
    return padding_mask


def freeze_conv_module(conv_module: nn.Module):
    # Fix patch embedding for padding
    conv_module.weight.data.fill_(1)
    conv_module.weight.requires_grad = False
    if conv_module.bias is not None:
        conv_module.bias.data.fill_(0)
        conv_module.bias.requires_grad = False


def safe_torch_load(path, map_location="cpu"):
    return torch.load(path, map_location=map_location, weights_only=False)

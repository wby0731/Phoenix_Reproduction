import math

import torch
from torch import nn


def mean_flat(tensor: torch.Tensor):
    return tensor.mean(dim=list(range(1, len(tensor.shape))))


def sum_flat(tensor: torch.Tensor):
    return tensor.sum(dim=list(range(1, len(tensor.shape))))


def ConvNd(dims: int, *args, **kwargs):
    if dims == 1:
        return nn.Conv1d(*args, **kwargs)
    elif dims == 2:
        return nn.Conv2d(*args, **kwargs)
    elif dims == 3:
        return nn.Conv3d(*args, **kwargs)
    else:
        raise ValueError(f"unsupported dimensions: {dims}")


def AvgPoolNd(dims: int, *args, **kwargs):
    if dims == 1:
        return nn.AvgPool1d(*args, **kwargs)
    elif dims == 2:
        return nn.AvgPool2d(*args, **kwargs)
    elif dims == 3:
        return nn.AvgPool3d(*args, **kwargs)
    else:
        raise ValueError(f"unsupported dimensions: {dims}")


def zero_module(module: nn.Module):
    for p in module.parameters():
        _ = p.detach().zero_()
    return module


def scale_module(module: nn.Module, scale: float):
    for p in module.parameters():
        _ = p.detach().mul_(scale)
    return module


def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10000):
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=half, dtype=torch.float32)
        / half
    ).to(timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding

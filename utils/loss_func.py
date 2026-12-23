import typing as T

import numpy as np
import numpy.typing as npt
import torch


def normal_kl(
    mean_1: torch.Tensor | npt.NDArray[np.floating] | T.Any,
    log_var_1: torch.Tensor | npt.NDArray[np.floating] | T.Any,
    mean_2: torch.Tensor | npt.NDArray[np.floating] | T.Any,
    log_var_2: torch.Tensor | npt.NDArray[np.floating] | T.Any,
):
    tensor = None
    for obj in (mean_1, log_var_1, mean_2, log_var_2):
        if isinstance(obj, torch.Tensor):
            tensor = obj
            break

    assert tensor is not None, "at least one argument must be Tensor"

    log_var_1, log_var_2 = [
        x if isinstance(x, torch.Tensor) else torch.tensor(x).to(tensor)
        for x in (log_var_1, log_var_2)
    ]

    return 0.5 * (
        -1.0
        + log_var_2
        - log_var_1
        + torch.exp(log_var_1 - log_var_2)
        + ((mean_1 - mean_2) ** 2) * torch.exp(-log_var_2)
    )


def approx_standard_normal_cdf(x: torch.Tensor):
    """
    A fast approximation of the cumulative distribution function of the
    standard normal.
    """
    return 0.5 * (
        1.0 + torch.tanh(torch.from_numpy(np.sqrt(2.0 / np.pi)) * (x + 0.044715 * torch.pow(x, 3)))
    )


def discretized_gaussian_log_likelihood(
    x: torch.Tensor, *, means: torch.Tensor, log_scales: torch.Tensor
):
    assert x.shape == means.shape == log_scales.shape
    centered_x = x - means
    inv_stdv = torch.exp(-log_scales)
    plus_in = inv_stdv * (centered_x + 1.0 / 255.0)
    cdf_plus = approx_standard_normal_cdf(plus_in)
    min_in = inv_stdv * (centered_x - 1.0 / 255.0)
    cdf_min = approx_standard_normal_cdf(min_in)
    log_cdf_plus = torch.log(cdf_plus.clamp(min=1e-12))
    log_one_minus_cdf_min = torch.log((1.0 - cdf_min).clamp(min=1e-12))
    cdf_delta = cdf_plus - cdf_min
    log_probs = torch.where(
        x < -0.999,
        log_cdf_plus,
        torch.where(
            x > 0.999, log_one_minus_cdf_min, torch.log(cdf_delta.clamp(min=1e-12))
        ),
    )
    assert log_probs.shape == x.shape
    return log_probs

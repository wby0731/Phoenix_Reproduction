import enum
import math
import typing as T

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

from model.nn import mean_flat
from model.unet import UNetModel
from utils.loss_func import discretized_gaussian_log_likelihood, normal_kl


def get_named_beta_schedule(schedule_name: str, num_diffusion_timesteps: int):
    if schedule_name == "linear":
        scale = 1000 / num_diffusion_timesteps
        beta_start = scale * 0.0001
        beta_end = scale * 0.02
        return np.linspace(beta_start, beta_end, num_diffusion_timesteps)
    elif schedule_name == "cosine":
        return betas_for_alpha_bar(
            num_diffusion_timesteps,
            alpha_bar=lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2,
        )
    else:
        raise NotImplementedError(f"unknown beta schedule: {schedule_name}")


def betas_for_alpha_bar(
    num_diffusion_timesteps: int,
    alpha_bar: T.Callable[[float], float],
    max_beta: float = 0.999,
) -> npt.NDArray[np.floating]:
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))

    return np.array(betas)


class ModelMeanType(enum.Enum):
    PREVIOUS_X = enum.auto()
    START_X = enum.auto()
    EPSILON = enum.auto()


class ModelVarType(enum.Enum):
    LEARNED = enum.auto()
    FIXED_SMALL = enum.auto()
    FIXED_LARGE = enum.auto()
    LEARNED_RANGE = enum.auto()


class LossType(enum.Enum):
    MSE = enum.auto()
    RESCALED_MSE = enum.auto()
    KL = enum.auto()
    RESCALED_KL = enum.auto()

    def is_vb(self):
        return self == LossType.KL or self == LossType.RESCALED_KL


class GaussianDiffusion:
    def __init__(
        self,
        *,
        betas: npt.NDArray[np.floating],
        model_mean_type: ModelMeanType,
        model_var_type: ModelVarType,
        loss_type: LossType,
        rescale_timesteps: bool = False,
    ) -> None:
        self._model_mean_type = model_mean_type
        self._model_var_type = model_var_type
        self._loss_type = loss_type
        self._rescale_timesteps = rescale_timesteps

        self._betas = betas
        assert len(self._betas.shape) == 1, "betas must 1-D"
        assert (betas > 0).all() and (betas <= 1).all()

        self._num_timesteps = int(betas.shape[0])

        alphas = 1.0 - betas
        self._alphas_cumprod = np.cumprod(alphas, axis=0)
        self._alphas_cumprod_prev = np.append(1.0, self._alphas_cumprod[:-1])
        self._alphas_cumprod_next = np.append(self._alphas_cumprod[1:], 0.0)

        assert self._alphas_cumprod_prev.shape == (self._num_timesteps,)

        self._sqrt_alphas_cumprod = np.sqrt(self._alphas_cumprod)
        self._sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self._alphas_cumprod)
        self._log_one_minus_alphas_cumprod = np.log(1.0 - self._alphas_cumprod)
        self._sqrt_recip_alphas_cumprod = np.sqrt(1.0 / self._alphas_cumprod)
        self._sqrt_recipm1_alphas_cumprod = np.sqrt(1.0 / self._alphas_cumprod - 1)

        self._posterior_variance = (
            self._betas
            * (1.0 - self._alphas_cumprod_prev)
            / (1.0 - self._alphas_cumprod)
        )
        self._posterior_log_variance_clipped = np.log(
            np.append(self._posterior_variance[1], self._posterior_variance[1:])
        )
        self._posterior_mean_coeff1 = (
            self._betas
            * np.sqrt(self._alphas_cumprod_prev)
            / (1.0 - self._alphas_cumprod)
        )
        self._posterior_mean_coeff2 = (
            (1.0 - self._alphas_cumprod_prev)
            * np.sqrt(alphas)
            / (1.0 - self._alphas_cumprod)
        )

    def q_mean_variance(self, x_start: torch.Tensor, t: torch.Tensor):
        mean = (
            _extract_into_tensor(self._sqrt_alphas_cumprod, t, x_start.shape) * x_start
        )
        variance = _extract_into_tensor(1.0 - self._alphas_cumprod, t, x_start.shape)
        log_variance = _extract_into_tensor(
            self._log_one_minus_alphas_cumprod, t, x_start.shape
        )
        return mean, variance, log_variance

    def q_sample(
        self, x_start: torch.Tensor, t: torch.Tensor, noise: T.Union[torch.Tensor, None]
    ):
        if noise is None:
            noise = torch.randn_like(x_start)
        assert noise.shape == x_start.shape
        return (
            _extract_into_tensor(self._sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + _extract_into_tensor(
                self._sqrt_one_minus_alphas_cumprod, t, x_start.shape
            )
            * noise
        )

    def q_posterior_mean_variance(
        self, x_start: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor
    ):
        assert x_start.shape == x_t.shape
        posterior_mean = (
            _extract_into_tensor(self._posterior_mean_coeff1, t, x_t.shape) * x_start
            + _extract_into_tensor(self._posterior_mean_coeff2, t, x_t.shape) * x_t
        )

        posterior_variance = _extract_into_tensor(
            self._posterior_variance, t, x_t.shape
        )
        posterior_log_variance_clipped = _extract_into_tensor(
            self._posterior_log_variance_clipped, t, x_t.shape
        )

        assert (
            posterior_mean.shape[0]
            == posterior_variance.shape[0]
            == posterior_log_variance_clipped.shape[0]
            == x_start.shape[0]
        )

        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def p_mean_variance(
        self,
        net: T.Union[UNetModel, nn.Module, T.Any],
        x: torch.Tensor,
        t: torch.Tensor,
        clip_denoised: bool = True,
        denoised_fn: T.Union[T.Callable[..., torch.Tensor], None] = None,
        model_kwargs: T.Union[T.Dict[str, T.Any], None] = None,
    ):
        if model_kwargs is None:
            model_kwargs = {}

        B, C = x.shape[:2]
        assert t.shape == (B,)
        model_output = net(x, self._scale_timesteps(t), **model_kwargs)

        if self._model_var_type in [ModelVarType.LEARNED, ModelVarType.LEARNED_RANGE]:
            assert model_output.shape == (B, C * 2, *x.shape[2:])
            model_output, model_var_values = torch.split(model_output, C, dim=1)
            if self._model_var_type == ModelVarType.LEARNED:
                model_log_variance = model_var_values
                model_variance = torch.exp(model_log_variance)
            else:
                min_log = _extract_into_tensor(
                    self._posterior_log_variance_clipped, t, x.shape
                )
                max_log = _extract_into_tensor(np.log(self._betas), t, x.shape)
                frac = (model_var_values + 1) / 2
                model_log_variance = frac * max_log + (1 - frac) * min_log
                model_variance = torch.exp(model_log_variance)
        else:
            model_variance, model_log_variance = {
                # for fixedlarge, we set the initial (log-)variance like so to get a better decoder log likelihood
                ModelVarType.FIXED_LARGE: (
                    np.append(self._posterior_variance[1], self._betas[1:]),
                    np.log(np.append(self._posterior_variance[1], self._betas[1:])),
                ),
                ModelVarType.FIXED_SMALL: (
                    self._posterior_variance,
                    self._posterior_log_variance_clipped,
                ),
            }[self._model_var_type]
            model_variance = _extract_into_tensor(model_variance, t, x.shape)
            model_log_variance = _extract_into_tensor(model_log_variance, t, x.shape)

        def process_x_start(x: torch.Tensor):
            if denoised_fn is not None:
                x = denoised_fn(x)
            if clip_denoised:
                return x.clamp(-1, 1)
            return x

        if self._model_mean_type == ModelMeanType.PREVIOUS_X:
            pred_x_start = process_x_start(
                self._predict_x_start_from_x_prev(x, t, model_output)
            )
            model_mean = model_output
        elif self._model_mean_type in [ModelMeanType.START_X, ModelMeanType.EPSILON]:
            if self._model_mean_type == ModelMeanType.START_X:
                pred_x_start = process_x_start(model_output)
            else:
                pred_x_start = process_x_start(
                    self._predict_x_start_from_eps(x, t, model_output)
                )

            model_mean, _, _ = self.q_posterior_mean_variance(pred_x_start, x, t)
        else:
            raise NotImplementedError(self._model_mean_type)

        assert (
            model_mean.shape
            == model_log_variance.shape
            == pred_x_start.shape
            == x.shape
        )

        return {
            "mean": model_mean,
            "variance": model_variance,
            "log_variance": model_log_variance,
            "pred_x_start": pred_x_start,
        }

    def _predict_x_start_from_eps(
        self, x_t: torch.Tensor, t: torch.Tensor, eps: torch.Tensor
    ):
        assert x_t.shape == eps.shape
        return (
            _extract_into_tensor(self._sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - _extract_into_tensor(self._sqrt_recipm1_alphas_cumprod, t, x_t.shape)
            * eps
        )

    def _predict_x_start_from_x_prev(
        self, x_t: torch.Tensor, t: torch.Tensor, x_prev: torch.Tensor
    ):
        assert x_t.shape == x_prev.shape
        # (x_prev - coef2 * x_t) / coef1
        return _extract_into_tensor(
            1.0 / self._posterior_mean_coeff1, t, x_t.shape
        ) * x_prev - _extract_into_tensor(
            self._posterior_mean_coeff2 / self._posterior_mean_coeff1, t, x_t.shape
        )

    def _predict_eps_from_x_start(
        self, x_t: torch.Tensor, t: torch.Tensor, pred_x_start: torch.Tensor
    ):
        return (
            _extract_into_tensor(self._sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - pred_x_start
        ) / _extract_into_tensor(self._sqrt_recipm1_alphas_cumprod, t, x_t.shape)

    def _scale_timesteps(self, t: torch.Tensor):
        if self._rescale_timesteps:
            return t.float() * (1000.0 / self._num_timesteps)
        return t

    def p_sample(
        self,
        net: T.Union[UNetModel, nn.Module, T.Any],
        x: torch.Tensor,
        t: torch.Tensor,
        clip_denoised: bool = True,
        denoised_fn: T.Union[T.Callable[..., torch.Tensor], None] = None,
        model_kwargs: T.Union[T.Dict[str, T.Any], None] = None,
    ):
        out = self.p_mean_variance(
            net,
            x,
            t,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            model_kwargs=model_kwargs,
        )

        noise = torch.randn_like(x)
        # t = 0, no noise
        nonzero_mask = (t != 0).float().view(-1, *([1] * (len(x.shape) - 1)))
        sample = (
            out["mean"] + nonzero_mask * torch.exp(0.5 * out["log_variance"]) * noise
        )
        return {"sample": sample, "pred_x_start": out["pred_x_start"]}

    def p_sample_loop(
        self,
        net: T.Union[UNetModel, nn.Module, T.Any],
        shape: T.Union[T.Tuple[int, ...], T.List[int]],
        noise: T.Union[torch.Tensor, None] = None,
        clip_denoised: bool = True,
        denoised_fn: T.Union[T.Callable[..., torch.Tensor], None] = None,
        model_kwargs: T.Union[T.Dict[str, T.Any], None] = None,
        device: T.Union[str, torch.device, None] = None,
        progress: bool = False,
    ):
        final = None
        for sample in self.p_sample_loop_progressive(
            net,
            shape,
            noise=noise,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            model_kwargs=model_kwargs,
            device=device,
            progress=progress,
        ):
            final = sample

        assert final is not None
        return final["sample"]

    def p_sample_loop_progressive(
        self,
        net: T.Union[UNetModel, nn.Module, T.Any],
        shape: T.Union[T.Tuple[int, ...], T.List[int]],
        noise: T.Union[torch.Tensor, None] = None,
        clip_denoised: bool = True,
        denoised_fn: T.Union[T.Callable[..., torch.Tensor], None] = None,
        model_kwargs: T.Union[T.Dict[str, T.Any], None] = None,
        device: T.Union[str, torch.device, None] = None,
        progress: bool = False,
    ):
        if device is None:
            device = next(net.parameters()).device

        assert isinstance(shape, (tuple, list))
        if noise is not None:
            img = noise
        else:
            img = torch.randn(*shape, device=device)

        indices = list(range(self._num_timesteps))[::-1]

        if progress:
            from tqdm.auto import tqdm

            indices = tqdm(indices)

        for i in indices:
            t = torch.tensor([i] * shape[0], device=device)
            with torch.no_grad():
                out = self.p_sample(
                    net,
                    img,
                    t,
                    clip_denoised=clip_denoised,
                    denoised_fn=denoised_fn,
                    model_kwargs=model_kwargs,
                )
                yield out
                img = out["sample"]

    def ddim_sample(
        self,
        net: T.Union[UNetModel, nn.Module, T.Any],
        x: torch.Tensor,
        t: torch.Tensor,
        clip_denoised: bool = True,
        denoised_fn: T.Union[T.Callable[..., torch.Tensor], None] = None,
        model_kwargs: T.Union[T.Dict[str, T.Any], None] = None,
        eta: float = 0.0,
    ):
        out = self.p_mean_variance(
            net,
            x,
            t,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            model_kwargs=model_kwargs,
        )

        # Usually our model outputs epsilon, but we re-derive it
        # in case we used x_start or x_prev prediction.
        eps = self._predict_eps_from_x_start(x, t, out["pred_x_start"])
        alpha_bar = _extract_into_tensor(self._alphas_cumprod, t, x.shape)
        alpha_bar_prev = _extract_into_tensor(self._alphas_cumprod_prev, t, x.shape)

        sigma = (
            eta
            * torch.sqrt((1 - alpha_bar_prev) / (1 - alpha_bar))
            * torch.sqrt(1 - alpha_bar / alpha_bar_prev)
        )
        
        mean_pred = (
            out["pred_x_start"] * torch.sqrt(alpha_bar_prev)
            + torch.sqrt(1 - alpha_bar_prev - sigma**2) * eps
        )

        # no noise when t == 0
        nonzero_mask = (t != 0).float().view(-1, *([1] * (len(x.shape) - 1)))
        
        if eta > 0.0 and (t != 0).any():
            noise = torch.randn_like(x)
            sample = mean_pred + nonzero_mask * sigma * noise
        else:
            sample = mean_pred
        return {"sample": sample, "pred_x_start": out["pred_x_start"]}

    def ddim_reverse_sample(
        self,
        net: T.Union[UNetModel, nn.Module, T.Any],
        x: torch.Tensor,
        t: torch.Tensor,
        clip_denoised: bool = True,
        denoised_fn: T.Union[T.Callable[..., torch.Tensor], None] = None,
        model_kwargs: T.Union[T.Dict[str, T.Any], None] = None,
        eta: float = 0.0,
    ):
        assert eta == 0.0, "Reverse ODE only for deterministic path"
        out = self.p_mean_variance(
            net,
            x,
            t,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            model_kwargs=model_kwargs,
        )

        # Usually out model outputs epsilon, but we re-derive it
        # in case we used x_start or x_prev prediction.
        eps = (
            _extract_into_tensor(self._sqrt_recip_alphas_cumprod, t, x.shape) * x
            - out["pred_x_start"]
        ) / _extract_into_tensor(self._sqrt_recipm1_alphas_cumprod, t, x.shape)
        alpha_bar_next = _extract_into_tensor(self._alphas_cumprod_next, t, x.shape)

        # Equation 12. reversed
        mean_pred = (
            out["pred_x_start"] * torch.sqrt(alpha_bar_next)
            + torch.sqrt(1 - alpha_bar_next) * eps
        )

        return {"sample": mean_pred, "pred_x_start": out["pred_x_start"]}

    def ddim_sample_loop(
        self,
        net: T.Union[UNetModel, nn.Module, T.Any],
        shape: T.Union[T.Tuple[int, ...], T.List[int]],
        noise: T.Union[torch.Tensor, None] = None,
        clip_denoised: bool = True,
        denoised_fn: T.Union[T.Callable[..., torch.Tensor], None] = None,
        model_kwargs: T.Union[T.Dict[str, T.Any], None] = None,
        device: T.Union[str, torch.device, None] = None,
        progress: bool = False,
        eta: float = 0.0,
    ):
        final = None
        for sample in self.ddim_sample_loop_progressive(
            net,
            shape,
            noise=noise,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            model_kwargs=model_kwargs,
            device=device,
            progress=progress,
            eta=eta,
        ):
            final = sample

        assert final is not None
        return final["sample"]

    def ddim_sample_loop_progressive(
        self,
        net: T.Union[UNetModel, nn.Module, T.Any],
        shape: T.Union[T.Tuple[int, ...], T.List[int]],
        noise: T.Union[torch.Tensor, None] = None,
        clip_denoised: bool = True,
        denoised_fn: T.Union[T.Callable[..., torch.Tensor], None] = None,
        model_kwargs: T.Union[T.Dict[str, T.Any], None] = None,
        device: T.Union[str, torch.device, None] = None,
        progress: bool = False,
        eta: float = 0.0,
    ):
        if device is None:
            device = next(net.parameters()).device

        assert isinstance(shape, (tuple, list))
        if noise is not None:
            img = noise
        else:
            img = torch.randn(*shape, device=device)

        indices = list(range(self._num_timesteps))[::-1]

        if progress:
            from tqdm.auto import tqdm

            indices = tqdm(indices)

        for i in indices:
            t = torch.tensor([i] * shape[0], device=device)
            with torch.no_grad():
                out = self.ddim_sample(
                    net,
                    img,
                    t,
                    clip_denoised=clip_denoised,
                    denoised_fn=denoised_fn,
                    model_kwargs=model_kwargs,
                    eta=eta,
                )
                yield out
                img = out["sample"]

    def training_losses(
        self,
        net: T.Union[UNetModel, nn.Module, T.Any],
        x_start: torch.Tensor,
        t: torch.Tensor,
        model_kwargs: T.Union[T.Dict[str, T.Any], None] = None,
        noise: T.Union[torch.Tensor, None] = None,
    ) -> dict[str, torch.Tensor]:
        if model_kwargs is None:
            model_kwargs = {}

        if noise is None:
            noise = torch.randn_like(x_start)

        x_t = self.q_sample(x_start, t, noise=noise)

        terms = {}
        if self._loss_type == LossType.KL or self._loss_type == LossType.RESCALED_KL:
            terms["loss"] = self._vb_terms_bpd(
                net=net,
                x_start=x_start,
                x_t=x_t,
                t=t,
                clip_denoised=False,
                model_kwargs=model_kwargs,
            )["output"]
            if self._loss_type == LossType.RESCALED_KL:
                terms["loss"] *= self._num_timesteps
        elif (
            self._loss_type == LossType.MSE or self._loss_type == LossType.RESCALED_MSE
        ):
            model_output = net(x_t, self._scale_timesteps(t), **model_kwargs)
            if self._model_var_type in [
                ModelVarType.LEARNED,
                ModelVarType.LEARNED_RANGE,
            ]:
                B, C = x_t.shape[:2]
                assert model_output.shape == (B, C * 2, *x_t.shape[2:])
                model_output, model_var_values = torch.split(model_output, C, dim=1)

                # Learn the variance using the variational bound, but don't let it affect out mean prediction
                frozen_out = torch.cat([model_output.detach(), model_var_values], dim=1)
                terms["vb"] = self._vb_terms_bpd(
                    net=lambda *args, r=frozen_out: r,
                    x_start=x_start,
                    x_t=x_t,
                    t=t,
                    clip_denoised=False,
                )["output"]

                if self._loss_type == LossType.RESCALED_MSE:
                    # Divide by 1000 for equivalence with initial implementation
                    # Without a factor of 1 / 1000, the VB term hurts the MSE term
                    terms["vb"] *= self._num_timesteps / 1000.0

            target = {
                ModelMeanType.PREVIOUS_X: self.q_posterior_mean_variance(
                    x_start=x_start, x_t=x_t, t=t
                )[0],
                ModelMeanType.START_X: x_start,
                ModelMeanType.EPSILON: noise,
            }[self._model_mean_type]
            assert model_output.shape == target.shape == x_start.shape
            terms["mse"] = mean_flat((target - model_output) ** 2)

            if "vb" in terms:
                terms["loss"] = terms["mse"] + terms["vb"]
            else:
                terms["loss"] = terms["mse"]
        else:
            raise NotImplementedError(self._loss_type)

        return terms

    def _vb_terms_bpd(
        self,
        net: T.Union[UNetModel, nn.Module, T.Any],
        x_start: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
        clip_denoised: bool = True,
        model_kwargs: T.Union[T.Dict[str, T.Any], None] = None,
    ):
        true_mean, _, true_log_variance_clipped = self.q_posterior_mean_variance(
            x_start=x_start, x_t=x_t, t=t
        )

        out = self.p_mean_variance(
            net, x_t, t, clip_denoised=clip_denoised, model_kwargs=model_kwargs
        )

        kl = normal_kl(
            true_mean, true_log_variance_clipped, out["mean"], out["log_variance"]
        )
        kl = mean_flat(kl) / np.log(2.0)

        decoder_nll = -discretized_gaussian_log_likelihood(
            x_start, means=out["mean"], log_scales=0.5 * out["log_variance"]
        )

        assert decoder_nll.shape == x_start.shape
        decoder_nll = mean_flat(decoder_nll) / np.log(2.0)

        # At the first timestep return the decoder NLL, otherwise return KL(q(x_{t-1}|x_t,x_0) || p(x_{t-1}|x_t))
        output = torch.where((t == 0), decoder_nll, kl)
        return {"output": output, "pred_x_start": out["pred_x_start"]}

    @property
    def num_timesteps(self):
        return self._num_timesteps


def _extract_into_tensor(
    arr: np.ndarray,
    timesteps: torch.Tensor,
    broadcast_shape: T.Union[T.Tuple[int, ...], T.List[int]],
):
    res = torch.from_numpy(arr).to(device=timesteps.device)[timesteps].float()
    while len(res.shape) < len(broadcast_shape):
        res = res[..., None]
    return res.expand(broadcast_shape)

import typing as T

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

from model.ddpm import (
    GaussianDiffusion,
    get_named_beta_schedule,
    LossType,
    ModelMeanType,
    ModelVarType,
)
from model.unet import UNetModel


def space_timesteps(
    num_timesteps: int, section_counts: tuple[int, ...] | list[int] | str
) -> set[int]:
    if isinstance(section_counts, str):
        if section_counts.startswith("ddim"):
            desired_count = int(section_counts[len("ddim") :])
            for i in range(1, num_timesteps):
                if len(range(0, num_timesteps, i)) == desired_count:
                    return set(range(0, num_timesteps, i))

            raise ValueError(
                f"cannot create exactly {num_timesteps} steps with an integer stride"
            )

        section_counts = [int(x) for x in section_counts.split(",")]
    size_per = num_timesteps // len(section_counts)
    extra = num_timesteps % len(section_counts)
    start_index = 0

    all_steps: list[int] = []
    for i, section_count in enumerate(section_counts):
        size = size_per + (1 if i < extra else 0)
        if size < section_count:
            raise ValueError(
                f"cannot divide section of {size} steps into {section_count}"
            )

        if section_count <= 1:
            frac_stride = 1
        else:
            frac_stride = (size - 1) / (section_count - 1)

        cur_index = 0.0
        taken_steps: list[int] = []
        for _ in range(section_count):
            taken_steps.append(start_index + round(cur_index))
            cur_index += frac_stride

        all_steps += taken_steps
        start_index += size

    return set(all_steps)


class _WrappedModel:
    def __init__(
        self,
        model: UNetModel | nn.Module,
        timesteps_map: npt.NDArray[np.int_] | list[int],
        rescale_timesteps: bool,
        original_num_steps: int,
    ) -> None:
        self._model = model
        self._timestep_map = timesteps_map
        self._rescale_timesteps = rescale_timesteps
        self._original_num_steps = original_num_steps

    def __call__(self, x: torch.Tensor, timesteps: torch.Tensor, **kwargs):
        map_tensor = torch.tensor(
            self._timestep_map, device=timesteps.device, dtype=timesteps.dtype
        )
        new_timesteps = map_tensor[timesteps]
        if self._rescale_timesteps:
            new_timesteps = new_timesteps.float() * (1000.0 / self._original_num_steps)
        return self._model(x, new_timesteps, **kwargs)


class SpacedDiffusion(GaussianDiffusion):
    def __init__(
        self,
        use_timesteps: T.Union[T.Tuple[int, ...], T.List[int], T.Set[int]],
        **kwargs,
    ) -> None:
        self._use_timesteps = set(use_timesteps)
        self._timestep_map = []
        self._original_num_steps = len(kwargs["betas"])

        base_diffusion = GaussianDiffusion(**kwargs)
        last_alpha_cumprod = 1.0

        new_betas = []
        for i, alpha_cumprod in enumerate(base_diffusion._alphas_cumprod):
            if i in self._use_timesteps:
                new_betas.append(1 - alpha_cumprod / last_alpha_cumprod)
                last_alpha_cumprod = alpha_cumprod
                self._timestep_map.append(i)

        kwargs["betas"] = np.array(new_betas)
        super().__init__(**kwargs)

    def p_mean_variance(self, net: T.Union[UNetModel, nn.Module], *args, **kwargs):
        return super().p_mean_variance(self._wrap_model(net), *args, **kwargs)  # type: ignore

    def training_losses(self, net: T.Union[UNetModel, nn.Module], *args, **kwargs):
        return super().training_losses(self._wrap_model(net), *args, **kwargs)  # type: ignore

    def _wrap_model(self, net: T.Union[UNetModel, nn.Module]):
        if isinstance(net, _WrappedModel):
            return net
        return _WrappedModel(
            net, self._timestep_map, self._rescale_timesteps, self._original_num_steps
        )

    @T.override
    def _scale_timesteps(self, t: torch.Tensor):
        return t

def create_model(
    in_channels: int,
    num_channels: int,
    num_res_blocks: int,
    channels_mult: tuple[int, ...] | list[int],
    learn_sigma: bool,
    use_checkpoint: bool,
    attention_resolutions: list[int] | tuple[int, ...],
    num_heads: int,
    num_heads_upsample: int,
    use_scale_shift_norm: bool,
    dropout: float,
):
    return UNetModel(
        in_channels=in_channels,
        model_channels=num_channels,
        out_channels=(in_channels if not learn_sigma else in_channels * 2),
        num_res_blocks=num_res_blocks,
        attention_resolutions=tuple(attention_resolutions),
        dropout=dropout,
        channels_mult=channels_mult,
        num_classes=None,
        use_checkpoint=use_checkpoint,
        num_heads=num_heads,
        num_heads_upsample=num_heads_upsample,
        use_scale_shift_norm=use_scale_shift_norm,
    )


def create_gaussian_diffusion(
    *,
    steps: int = 1000,
    learn_sigma: bool = False,
    sigma_small: bool = False,
    noise_schedule: str = "linear",
    use_kl: bool = False,
    predict_x_start: bool = False,
    rescale_timesteps: bool = False,
    rescale_learned_sigmas: bool = False,
    timestep_respacing: list[int] | str = "",
):
    betas = get_named_beta_schedule(noise_schedule, steps)
    if use_kl:
        loss_type = LossType.RESCALED_KL
    elif rescale_learned_sigmas:
        loss_type = LossType.RESCALED_MSE
    else:
        loss_type = LossType.MSE

    if not timestep_respacing:
        timestep_respacing = [steps]

    return SpacedDiffusion(
        use_timesteps=space_timesteps(steps, timestep_respacing),
        betas=betas,
        model_mean_type=ModelMeanType.EPSILON
        if not predict_x_start
        else ModelMeanType.START_X,
        model_var_type=(
            ModelVarType.FIXED_LARGE if not sigma_small else ModelVarType.FIXED_SMALL
        )
        if not learn_sigma
        else ModelVarType.LEARNED_RANGE,
        loss_type=loss_type,
        rescale_timesteps=rescale_timesteps,
    )


if __name__ == "__main__":
    in_channels = 3
    num_channels = 128
    out_channels = 3
    num_res_blocks = 2
    learn_sigma = False
    attention_resolutions = [4, 8]
    channels_mult = [1, 2, 2, 2]
    dropout = 0.0
    use_scale_shift_norm = True
    num_heads = 4
    num_heads_upsample = -1
    num_classes = None
    use_checkpoints = False

    model = UNetModel(
        in_channels=3,
        model_channels=num_channels,
        out_channels=out_channels,
        num_res_blocks=num_res_blocks,
        attention_resolutions=attention_resolutions,
        dropout=dropout,
        channels_mult=channels_mult,
        num_classes=num_classes,
        use_checkpoint=use_checkpoints,
        num_heads=num_heads,
        num_heads_upsample=num_heads_upsample,
        use_scale_shift_norm=use_scale_shift_norm,
    )

    for key, value in model.state_dict().items():
        print(type(value))
        break
    # print(model, file=open("model.txt", "w"))
    # for key, _ in model.named_parameters():
    #     print(key, file=open("parameter.txt", "a"))

    # from utils.help_func import find_personalized_layer
    # start_index, personalized_layer_keys = find_personalized_layer(model, len(channels_mult), num_res_blocks, 2)
    # print(start_index)
    # print(personalized_layer_keys)

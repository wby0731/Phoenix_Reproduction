import math
import typing as T
from abc import abstractmethod

import torch
from torch import nn

import model.nn as mdn


class TimestepBlock(nn.Module):
    @abstractmethod
    def forward(self, x: torch.Tensor, emb: torch.Tensor):
        raise NotImplementedError("forward method is not implemented")


class TimestepEmbedSequential(nn.Sequential, TimestepBlock):  # pyright: ignore[reportUnsafeMultipleInheritance, reportIncompatibleVariableOverride]
    def forward(self, x: torch.Tensor, emb: torch.Tensor | None):  # pyright: ignore[reportIncompatibleMethodOverride, reportImplicitOverride]
        for layer in self:
            if isinstance(layer, TimestepBlock):
                x = layer(x, emb)
            else:
                x = layer(x)
        return x


class Upsample(nn.Module):
    def __init__(self, channels: int, use_conv: bool, dims: int = 2) -> None:
        super().__init__()
        self._channels: int = channels
        self._use_conv: bool = use_conv
        self._dims: int = dims
        if use_conv:
            self._conv = mdn.ConvNd(dims, channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor):
        assert x.shape[1] == self._channels
        if self._dims == 3:
            x = nn.functional.interpolate(
                x, (x.shape[2], x.shape[3] * 2, x.shape[4] * 2), mode="nearest"
            )
        else:
            x = nn.functional.interpolate(x, scale_factor=2, mode="nearest")
        if self._use_conv:
            x = self._conv(x)
        return x

    def init(self):
        def _reset_if_exists(module: nn.Module):
            if hasattr(module, "reset_parameters") and callable(
                module.reset_parameters
            ):
                module.reset_parameters()

        self.apply(_reset_if_exists)


class Downsample(nn.Module):
    def __init__(self, channels: int, use_conv: bool, dims: int = 2) -> None:
        super().__init__()
        self._channels = channels
        self._use_conv = use_conv
        self._dims = dims

        stride = 2 if dims != 3 else (1, 2, 2)
        if use_conv:
            self._op = mdn.ConvNd(dims, channels, channels, 3, stride=stride, padding=1)
        else:
            self._op = mdn.AvgPoolNd(dims, stride)

    def forward(self, x: torch.Tensor):
        assert x.shape[1] == self._channels
        return self._op(x)


class ResBlock(TimestepBlock):
    def __init__(
        self,
        channels: int,
        emb_channels: int,
        dropout: float,
        out_channels: int | None = None,
        use_conv: bool = False,
        use_scale_shift_norm: bool = False,
        dims: int = 2,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self._channels = channels
        self._emb_channels = emb_channels
        self._dropout = dropout
        self._out_channels = out_channels or channels
        self._use_conv = use_conv
        self._use_checkpoint = use_checkpoint
        self._use_scale_shift_norm = use_scale_shift_norm

        self._in_layers = nn.Sequential(
            nn.GroupNorm(32, channels),
            nn.SiLU(),
            mdn.ConvNd(dims, channels, self._out_channels, 3, padding=1),
        )

        self._emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(
                emb_channels,
                2 * self._channels if use_scale_shift_norm else self._out_channels,
            ),
        )

        self._out_layers = nn.Sequential(
            nn.GroupNorm(32, self._out_channels),
            nn.SiLU(),
            nn.Dropout(p=dropout),
            mdn.zero_module(
                mdn.ConvNd(dims, self._out_channels, self._out_channels, 3, padding=1)
            ),
        )

        if self._out_channels == channels:
            self._skip_connection = nn.Identity()
        elif use_conv:
            self._skip_connection = mdn.ConvNd(
                dims, channels, self._out_channels, 3, padding=1
            )
        else:
            self._skip_connection = mdn.ConvNd(dims, channels, self._out_channels, 1)

    def forward(self, x: torch.Tensor, emb: torch.Tensor):
        h = self._in_layers(x)
        emb_out = self._emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]

        if self._use_scale_shift_norm:
            out_norm, out_rest = self._out_layers[0], self._out_layers[1:]
            scale, shift = torch.chunk(emb_out, 2, dim=1)
            h = out_norm(h) * (1 + scale) + shift
            h = out_rest(h)
        else:
            h = h + emb_out
            h = self._out_layers(h)

        return self._skip_connection(x) + h

    def init(self):
        def _reset_if_exists(module: nn.Module):
            if hasattr(module, "reset_parameters") and callable(
                module.reset_parameters
            ):
                module.reset_parameters()

        self.apply(_reset_if_exists)


class AttentionBlock(nn.Module):
    def __init__(
        self, channels: int, num_heads: int = 1, use_checkpoint: bool = False
    ) -> None:
        super().__init__()
        self._channels = channels
        self._num_heads = num_heads
        self._use_checkpoint = use_checkpoint

        self._norm = nn.GroupNorm(32, channels)
        self._qkv = mdn.ConvNd(1, channels, channels * 3, 1)
        self._attention = QKVAttention()
        self._proj_out = mdn.zero_module(mdn.ConvNd(1, channels, channels, 1))

    def forward(self, x: torch.Tensor):
        b, c, *spatial = x.shape
        x = x.reshape(b, c, -1)
        qkv = self._qkv(self._norm(x))
        qkv = qkv.reshape(b * self._num_heads, -1, qkv.shape[2])
        h = self._attention(qkv)
        h = h.reshape(b, -1, h.shape[-1])
        h = self._proj_out(h)
        return (x + h).reshape(b, c, *spatial)

    def init(self):
        def _reset_if_exists(module: nn.Module):
            if hasattr(module, "reset_parameters") and callable(
                module.reset_parameters
            ):
                module.reset_parameters()

        self.apply(_reset_if_exists)


class QKVAttention(nn.Module):
    def forward(self, qkv: torch.Tensor):
        ch = qkv.shape[1] // 3
        q, k, v = torch.split(qkv, ch, dim=1)
        scale = 1 / math.sqrt(math.sqrt(ch))
        weight = torch.einsum("bct,bcs->bts", q * scale, k * scale)
        weight = torch.softmax(weight, dim=-1).type(weight.dtype)
        return torch.einsum("bts,bcs->bct", weight, v)


class UNetModel(nn.Module):
    def __init__(
        self,
        in_channels: int,
        model_channels: int,
        out_channels: int,
        num_res_blocks: int,
        attention_resolutions: list[int] | tuple[int, ...],
        dropout: float = 0.0,
        channels_mult: tuple[int, ...] | list[int] = (1, 2, 4, 8),
        conv_resample: bool = True,
        dims: int = 2,
        num_classes: int | None = None,
        use_checkpoint: bool = False,
        num_heads: int = 1,
        num_heads_upsample: int = -1,
        use_scale_shift_norm: bool = False,
    ) -> None:
        super().__init__()

        if num_heads_upsample == -1:
            num_heads_upsample = num_heads

        self._in_channels = in_channels
        self._model_channels = model_channels
        self._out_channels = out_channels
        self._num_res_blocks = num_res_blocks
        self._attention_resolutions = attention_resolutions
        self._dropout = dropout
        self._channels_mult = channels_mult
        self._conv_resample = conv_resample
        self._num_classes = num_classes
        self._use_checkpoint = use_checkpoint
        self._num_heads = num_heads
        self._num_heads_upsample = num_heads_upsample

        time_embedding_dim = model_channels * 4
        self._time_embedding = nn.Sequential(
            nn.Linear(model_channels, time_embedding_dim),
            nn.SiLU(),
            nn.Linear(time_embedding_dim, time_embedding_dim),
        )

        if self._num_classes is not None:
            self._label_embedding = nn.Embedding(self._num_classes, time_embedding_dim)

        self._input_blocks = nn.ModuleList(
            [
                TimestepEmbedSequential(
                    mdn.ConvNd(dims, in_channels, model_channels, 3, padding=1)
                )
            ]
        )

        input_block_channels = [model_channels]
        ch = model_channels

        # downsample factor
        ds = 1
        for level, mult in enumerate(channels_mult):
            for _ in range(num_res_blocks):
                layers: list[nn.Module] = [
                    ResBlock(
                        ch,
                        time_embedding_dim,
                        dropout,
                        mult * model_channels,
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]

                ch = mult * model_channels
                if ds in self._attention_resolutions:
                    layers.append(
                        AttentionBlock(
                            ch, use_checkpoint=use_checkpoint, num_heads=num_heads
                        )
                    )

                self._input_blocks.append(TimestepEmbedSequential(*layers))
                input_block_channels.append(ch)

            if level != len(channels_mult) - 1:
                self._input_blocks.append(
                    TimestepEmbedSequential(Downsample(ch, conv_resample, dims=dims))
                )
                input_block_channels.append(ch)
                ds *= 2

        self._middle_block = TimestepEmbedSequential(
            TimestepEmbedSequential(
                ResBlock(
                    ch,
                    time_embedding_dim,
                    dropout,
                    dims=dims,
                    use_checkpoint=use_checkpoint,
                    use_scale_shift_norm=use_scale_shift_norm,
                )
            ),
            AttentionBlock(ch, use_checkpoint=use_checkpoint, num_heads=num_heads),
            ResBlock(
                ch,
                time_embedding_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
        )

        self._output_blocks = nn.ModuleList([])
        for level, mult in list(enumerate(channels_mult))[::-1]:
            for i in range(num_res_blocks + 1):
                layers = [
                    ResBlock(
                        ch + input_block_channels.pop(),
                        time_embedding_dim,
                        dropout,
                        out_channels=model_channels * mult,
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]

                ch = model_channels * mult
                if ds in attention_resolutions:
                    layers.append(
                        AttentionBlock(
                            ch, use_checkpoint=use_checkpoint, num_heads=num_heads
                        )
                    )

                if level and i == num_res_blocks:
                    layers.append(Upsample(ch, conv_resample, dims=dims))
                    ds //= 2

                self._output_blocks.append(TimestepEmbedSequential(*layers))

        self._out = nn.Sequential(
            nn.GroupNorm(32, ch),
            nn.SiLU(),
            mdn.zero_module(
                mdn.ConvNd(dims, model_channels, out_channels, 3, padding=1)
            ),
        )

    @property
    def inner_type(self):
        return next(self._input_blocks.parameters()).dtype

    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        y: torch.Tensor | None = None,
    ):
        assert (y is not None) == (self._num_classes is not None), (
            "must specify y if and only if the model is class-conditional"
        )

        hs = []
        embedding = self._time_embedding(
            mdn.timestep_embedding(timesteps, dim=self._model_channels)
        )

        if self._num_classes is not None:
            assert y is not None
            assert y.shape == (x.shape[0],)
            embedding = embedding + self._label_embedding(y)

        h = x.type(self.inner_type)
        for module in self._input_blocks:
            h = module(h, embedding)
            hs.append(h)

        h = self._middle_block(h, embedding)
        for module in self._output_blocks:
            cat_in = torch.cat([h, hs.pop()], dim=1)
            h = module(cat_in, embedding)

        h = h.type(x.dtype)
        return self._out(h)

    @property
    def output_blocks(self):
        return self._output_blocks

    def init_personalized_layer(self, personalized_layer_start_index: int):
        assert personalized_layer_start_index < len(self._output_blocks)
        for i in range(personalized_layer_start_index, len(self._output_blocks)):
            for module in self._output_blocks[i].modules():
                if isinstance(module, (ResBlock, AttentionBlock, Upsample)):
                    module.init()

        for module in self._out.modules():
            if isinstance(module, (nn.GroupNorm, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                module.reset_parameters()

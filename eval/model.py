from turtle import forward

import torch
import typing as T

from typing_extensions import override

from torch import nn
from torchvision.models import inception_v3, Inception_V3_Weights


class LeNet(nn.Module):
    def __init__(
        self, image_inform: list[int] | tuple[int, int, int], num_classes: int
    ) -> None:
        super().__init__()

        assert isinstance(image_inform, (list, tuple)) and len(image_inform) == 3
        C, H, W = image_inform

        self._conv_block_1: nn.Sequential = nn.Sequential(
            nn.Conv2d(in_channels=C, out_channels=6, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2),
        )

        self._conv_block_2: nn.Sequential = nn.Sequential(
            nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2),
        )

        self._linear_block: nn.Sequential = nn.Sequential(
            nn.Linear(16 * ((H // 2 - 4) // 2) * ((W // 2 - 4) // 2), 120),
            nn.ReLU(),
            nn.Linear(120, 84),
        )

        self._out_layer: nn.Linear = nn.Linear(84, 10)

    @override
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        output = self._conv_block_1(input)
        output = self._conv_block_2(output)
        output = output.view(output.shape[0], -1)

        output = self._linear_block(output)
        output = nn.functional.relu(output)
        output = self._out_layer(output)
        return output


class LambdaLayer(nn.Module):
    def __init__(self, lamb: T.Callable[[torch.Tensor], torch.Tensor]) -> None:
        super().__init__()
        self._lamb: T.Callable[[torch.Tensor], torch.Tensor] = lamb

    @override
    def forward(self, input: torch.Tensor):
        return self._lamb(input)


class ResBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_channels: int,
        downsample: bool = False,
        use_shortcut: bool = False,
    ) -> None:
        super().__init__()
        self._use_shortcut: bool = use_shortcut

        if downsample:
            stride = 2
        else:
            stride = 1

        self._conv_block_1: nn.Sequential = nn.Sequential(
            nn.Conv2d(
                in_channels,
                num_channels,
                kernel_size=3,
                padding=1,
                stride=stride,
                bias=False,
            ),
            nn.BatchNorm2d(num_channels),
            nn.ReLU(),
        )

        self._conv_block_2: nn.Sequential = nn.Sequential(
            nn.Conv2d(num_channels, num_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(num_channels),
        )

        if use_shortcut:
            self._shortcut: LambdaLayer | nn.Identity = LambdaLayer(
                lambda x: nn.functional.pad(
                    x[:, :, ::stride, ::stride],
                    [0, 0, 0, 0, 0, num_channels - in_channels],
                    mode="constant",
                    value=0.0,
                )
            )
            # self._shortcut: nn.Sequential | nn.Identity = nn.Sequential(
            #     nn.Conv2d(in_channels, num_channels, kernel_size=1, stride=stride, bias=False),
            #     nn.BatchNorm2d(num_channels)
            # )
        else:
            self._shortcut = nn.Identity()

    @override
    def forward(self, input: torch.Tensor):
        output = self._conv_block_1(input)
        output = self._conv_block_2(output)
        input = self._shortcut(input)
        output += input

        output = nn.functional.relu(output)
        return output


class ResNet20(nn.Module):
    def __init__(
        self, image_inform: list[int] | tuple[int, int, int], num_classes: int
    ) -> None:
        super().__init__()

        assert isinstance(image_inform, (tuple, list)) and len(image_inform) == 3
        self._features: torch.Tensor | None = None

        C, _, _ = image_inform
        self._conv_block: nn.Sequential = nn.Sequential(
            nn.Conv2d(C, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
        )

        self._res_blocks_1: nn.Sequential = nn.Sequential(
            ResBlock(16, 16), ResBlock(16, 16), ResBlock(16, 16)
        )

        self._res_blocks_2: nn.Sequential = nn.Sequential(
            ResBlock(16, 32, downsample=True, use_shortcut=True),
            ResBlock(32, 32),
            ResBlock(32, 32),
        )

        self._res_blocks_3: nn.Sequential = nn.Sequential(
            ResBlock(32, 64, downsample=True, use_shortcut=True),
            ResBlock(64, 64),
            ResBlock(64, 64),
        )

        self._global_avg_pool: nn.AdaptiveAvgPool2d = nn.AdaptiveAvgPool2d((1, 1))

        self._linear: nn.Linear = nn.Linear(64, num_classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                _ = nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                _ = nn.init.constant_(module.weight, 1.0)
                _ = nn.init.constant_(module.bias, 0.0)

    @property
    def features(self) -> torch.Tensor:
        assert self._features is not None
        return self._features.cpu()

    @override
    def forward(self, input: torch.Tensor):
        output = self._conv_block(input)
        output = self._res_blocks_1(output)
        output = self._res_blocks_2(output)
        output = self._res_blocks_3(output)

        output = self._global_avg_pool(output)
        output = output.view(output.shape[0], -1)
        output = self._linear(output)
        return output


@T.final
class InceptionFeatureExtractor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        weights = Inception_V3_Weights.DEFAULT
        self._inception = inception_v3(weights=weights)
        self._inception = self._inception.eval()

    @T.override
    def forward(self, input: torch.Tensor):
        output = self._inception.Conv2d_1a_3x3(input)
        output = self._inception.Conv2d_2a_3x3(output)
        output = self._inception.Conv2d_2b_3x3(output)
        output = self._inception.maxpool1(output)
        output = self._inception.Conv2d_3b_1x1(output)
        output = self._inception.Conv2d_4a_3x3(output)
        output = self._inception.maxpool2(output)
        output = self._inception.Mixed_5b(output)
        output = self._inception.Mixed_5c(output)
        output = self._inception.Mixed_5d(output)
        output = self._inception.Mixed_6a(output)
        output = self._inception.Mixed_6b(output)
        output = self._inception.Mixed_6c(output)
        output = self._inception.Mixed_6d(output)
        output = self._inception.Mixed_6e(output)
        output = self._inception.Mixed_7a(output)
        output = self._inception.Mixed_7b(output)
        output = self._inception.Mixed_7c(output)

        output = torch.nn.functional.adaptive_avg_pool2d(output, (1, 1))
        output = torch.flatten(output, 1)
        return output

@T.final
class LeNetFeatureExtractor(nn.Module):
    def __init__(self, model: LeNet) -> None:
        super().__init__()
        self._model = model
        self._model = self._model.eval()
    
    @T.override
    def forward(self, input: torch.Tensor):
        output = self._model._conv_block_1(input)
        output = self._model._conv_block_2(output)
        output = output.view(output.shape[0], -1)
        output = self._model._linear_block(output)
        return output


class ResNet20FeatureExtractor(nn.Module):
    def __init__(self, model: ResNet20) -> None:
        super().__init__()
        
        self._model: ResNet20 = model
        self._model = self._model.eval()
    
    def forward(self, input: torch.Tensor):
        output = self._model._conv_block(input)
        output = self._model._res_blocks_1(output)
        output = self._model._res_blocks_2(output)
        output = self._model._res_blocks_3(output)
        output = self._model._global_avg_pool(output)
        output = output.view(output.shape[0], -1)
        return output
        
if __name__ == "__main__":
    # image_inform = (3, 32, 32)
    # num_classes = 10

    # model = ResNet20(image_inform, num_classes)
    # features = torch.rand(64, *image_inform)

    # print(model(features).shape)

    image_inform = (1, 28, 28)
    num_classes = 10

    model = LeNet(image_inform, num_classes)
    features = torch.rand(64, *image_inform)

    print(model(features).shape)

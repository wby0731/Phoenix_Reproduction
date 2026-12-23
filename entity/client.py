import copy
import pathlib
import logging
import typing as T

import torch

import utils.help_func as ut_help

from utils.data import CustomDataset, ClientDataset, GeneratedDataset
from model.unet import UNetModel
from model.ddpm import GaussianDiffusion
from torch.utils.data import DataLoader
from utils.resample import ScheduleSampler, LossAwareSampler
from eval.model import LeNet, ResNet20
from eval.precision_recall import knn_precision_recall_features


class Client:
    def __init__(
        self,
        dataset: ClientDataset,
        sampler: ScheduleSampler,
        pl_start_index: int,
        personalized_layer_info: list[str],
        test_model: LeNet | ResNet20,
        test_number: int,
        use_threshold_filter: bool,
        device: str | torch.device,
    ) -> None:
        self._dataset: ClientDataset = dataset
        self._sampler: ScheduleSampler = sampler
        self._personalized_layer_start_index: int = pl_start_index
        self._personalized_layer_info: list[str] = personalized_layer_info
        self._personalized_layer_parameter: dict[str, torch.Tensor] = {}

        self._test_number: int = test_number
        if use_threshold_filter:
            self._local_data_features: torch.Tensor = self._init_local_data_features(
                test_model, device
            )

    def train(
        self,
        global_model: UNetModel,
        diffusion_model: GaussianDiffusion,
        epoch: int,
        batch_size: int,
        lr: float,
        seed: int,
        device: str | torch.device,
        test_model: LeNet | ResNet20,
        logger: logging.Logger,
        client_id: int,
        test_generation: bool = False,
    ):
        local_model = copy.deepcopy(global_model)
        if len(self._personalized_layer_parameter) == 0:
            self._init_personalized_layer(global_model)

        local_model_dict: dict[str, torch.Tensor] = local_model.state_dict()
        for layer_info in self._personalized_layer_info:
            local_model_dict[layer_info] = (
                self._personalized_layer_parameter[layer_info].detach().clone()
            )

        error_keys = local_model.load_state_dict(local_model_dict)

        if len(error_keys.missing_keys) > 0 or len(error_keys.unexpected_keys) > 0:
            raise ValueError(
                f"load local model failed\nmissing keys: {error_keys.missing_keys}, unexpected keys: {error_keys.unexpected_keys}"
            )

        local_data_loader = DataLoader(
            self._dataset.dataset,
            batch_size,
            shuffle=True,
            worker_init_fn=ut_help.worker_init,
            generator=torch.Generator().manual_seed(seed),
        )

        for name, param in local_model.named_parameters():
            if name in self._personalized_layer_info:
                param.requires_grad = True

        local_model = local_model.to(device)
        optimizer = torch.optim.AdamW(local_model.parameters(), lr=lr)

        for e in range(epoch):
            batch_index = 0
            for x_start, _ in local_data_loader:
                x_start = x_start.to(device)

                t, weights = self._sampler.sample(x_start.shape[0], device)

                losses: dict[str, torch.Tensor] = diffusion_model.training_losses(
                    local_model, x_start, t
                )

                if isinstance(self._sampler, LossAwareSampler):
                    self._sampler.update_with_local_losses(
                        t, losses["loss"].detach().clone()
                    )

                loss = (losses["loss"] * weights).mean()

                if e % 5 == 0 and batch_index % 50 == 0:
                    logger.info(
                        f"client {client_id} - epoch {e} --- batch {batch_index} --- loss: {loss.item():.6f}"
                    )

                optimizer.zero_grad()
                _ = loss.backward()
                torch.nn.utils.clip_grad_norm_(local_model.parameters(), max_norm=1.0)
                _ = optimizer.step()
                batch_index += 1

        local_model = local_model.to("cpu")
        new_local_model_dict = local_model.state_dict()

        for personalized_layer_info in self._personalized_layer_info:
            self._personalized_layer_parameter[personalized_layer_info] = (
                new_local_model_dict[personalized_layer_info].detach().clone()
            )

        if test_generation:
            eval_result = self._test(local_model, diffusion_model, test_model, device)
            return new_local_model_dict, eval_result
        return new_local_model_dict, None

    def combine_dataset(self, global_shared_dataset: CustomDataset):
        self._dataset.combine_shared_dataset(global_shared_dataset)

    def _init_personalized_layer(self, local_model: UNetModel):
        local_model.init_personalized_layer(self._personalized_layer_start_index)

        local_model_dict: dict[str, torch.Tensor] = local_model.state_dict()
        for layer_info in self._personalized_layer_info:
            self._personalized_layer_parameter[layer_info] = (
                local_model_dict[layer_info].detach().clone()
            )

    def save_personalized_layer(self, client_id: int, path: pathlib.Path, exp_name: str):
        file_name = f"{exp_name}_client_{client_id}.pth"
        if not path.exists():
            path.mkdir(parents=True, exist_ok=True)
        torch.save(self._personalized_layer_parameter, path / file_name)
        
    @property
    def dataset_length(self):
        return len(self._dataset.dataset)

    @torch.no_grad()
    def _test(
        self,
        trained_net: UNetModel,
        diff_model: GaussianDiffusion,
        test_model: LeNet | ResNet20,
        device: str | torch.device,
    ):
        batch_size = 128
        generate_images: list[torch.Tensor] | torch.Tensor = []

        trained_net = trained_net.eval()
        trained_net = trained_net.to(device)

        for start_index in range(0, self._test_number, batch_size):
            cur_batch_size = (
                min(start_index + batch_size, self._test_number) - start_index
            )

            gen_images = diff_model.p_sample_loop(
                trained_net, shape=(cur_batch_size, *self._dataset.dataset.image_inform)
            )

            generate_images.append(gen_images)

        generate_images = torch.cat(generate_images)
        generated_dataset = GeneratedDataset(
            generate_images, self._dataset.dataset.test_transform
        )

        generated_dataloader = DataLoader(generated_dataset, batch_size)

        test_model = test_model.eval()
        test_model = test_model.to(device)

        generated_features: list[torch.Tensor] | torch.Tensor = []
        for img in generated_dataloader:
            img = img.to(device)
            _ = test_model(img)
            generated_features.append(test_model.features.detach().clone())

        generated_features = torch.cat(generated_features)

        eval_result = knn_precision_recall_features(
            self._local_data_features, generated_features
        )

        return eval_result

    @torch.no_grad()
    def _init_local_data_features(
        self,
        test_model: LeNet | ResNet20,
        device: str | torch.device,
        batch_size: int = 128,
    ):
        self._dataset.test()
        local_dataloader = DataLoader(self._dataset.dataset, batch_size)

        local_data_features: list[torch.Tensor] | torch.Tensor = []
        for img, _ in local_dataloader:
            img = img.to(device)
            _ = test_model(img)
            local_data_features.append(test_model.features.detach().clone())

        local_data_features = torch.cat(local_data_features)

        self._dataset.train()
        test_model = test_model.to("cpu")

        return local_data_features

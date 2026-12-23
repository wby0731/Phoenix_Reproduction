import torch
import numpy.typing as npt
import logging
import numpy as np
from utils.data import ServerDataset
from model.unet import UNetModel
from model.ddpm import GaussianDiffusion
from entity.utils import train_backbone_model
from utils.resample import UniformSampler, LossAwareSampler


class Server:
    def __init__(
        self, server_dataset: ServerDataset, sampler: UniformSampler | LossAwareSampler, num_clients: int, global_model: UNetModel
    ) -> None:
        self._dataset: ServerDataset = server_dataset
        # print(len(self._dataset.server_part))
        self._sampler: UniformSampler | LossAwareSampler = sampler
        self._online_client_set: list[int] = list(range(num_clients))
        self._last_counts: list[int] = [0] * num_clients
        self._weight_shapes: dict[str, list[int] | tuple[int, ...]] = {}
        
        for name, param in global_model.named_parameters():
            self._weight_shapes[name] = param.shape
        
    def warmup_train(
        self,
        global_model: UNetModel,
        diffusion_model: GaussianDiffusion,
        epoch: int,
        batch_size: int,
        lr: float,
        seed: int,
        device: str | torch.device,
        logger: logging.Logger
    ):
        
        global_model = train_backbone_model(
            global_model,
            diffusion_model,
            self._dataset.global_shared_data(),
            epoch,
            batch_size,
            lr,
            seed,
            self._sampler,
            device,
            logger
        )

        global_model = global_model.to("cpu")
        return global_model
    
    def shared_data_for_client(self):
        return self._dataset.shared_data_for_client()
    
    def _init_zero_weight_param(self):
        model_weights: dict[str, torch.Tensor] = {}
        for name, shape in self._weight_shapes.items():
            model_weights[name] = torch.zeros(size=shape, dtype=torch.float32)

        return model_weights
    
    @torch.no_grad()
    def aggregate_client_weights(self, client_weights: list[dict[str, torch.Tensor]], eval_results: list[dict[str, npt.NDArray[np.floating]]] | None = None):
        weights = self._init_zero_weight_param()
        
        for client_weight in client_weights:
            for name, weight in client_weight.items():
                _ = weights[name].add_(weight, alpha=1 / len(self._online_client_set))
        
        if eval_results is not None:
            raise NotImplementedError()
        
        return weights
    
from abc import ABC, ABCMeta, abstractmethod

import numpy as np
import numpy.typing as npt
import torch
import torch.distributed as dist
from typing_extensions import override

from model.ddpm import GaussianDiffusion


class ScheduleSampler(ABC):
    @abstractmethod
    def weights(self) -> npt.NDArray[np.floating]:
        raise NotImplementedError("")

    def sample(self, batch_size: int, device: str | torch.device):
        w = self.weights()
        p = w / np.sum(w)
        indices_np: npt.NDArray[np.intp] = np.random.choice(
            len(p), size=(batch_size,), p=p
        )
        indices = torch.from_numpy(indices_np).long().to(device)
        weights_np = 1 / (len(p) * p[indices_np])
        weights = torch.from_numpy(weights_np).float().to(device)
        return indices, weights


class UniformSampler(ScheduleSampler):
    def __init__(self, diffusion: GaussianDiffusion) -> None:
        super().__init__()
        self._diffusion: GaussianDiffusion = diffusion
        self._weights: npt.NDArray[np.floating] = np.ones([diffusion.num_timesteps])

    @override
    def weights(self):
        return self._weights


class LossAwareSampler(ScheduleSampler, metaclass=ABCMeta):
    def update_with_local_losses(
        self, local_timesteps: torch.Tensor, local_losses: torch.Tensor
    ):
        batch_sizes = [
            torch.tensor([0], dtype=torch.int32, device=local_timesteps.device)
            for _ in range(dist.get_world_size())
        ]
        dist.all_gather(
            batch_sizes,
            torch.tensor(
                [len(local_timesteps)], dtype=torch.int32, device=local_timesteps.device
            ),
        )

        # Pad all_gather batches to be the maximum batch size.
        batch_sizes = [int(x.item()) for x in batch_sizes]
        max_batch_size = max(batch_sizes)

        timestep_batches = [
            torch.zeros(max_batch_size).to(local_timesteps) for bs in batch_sizes
        ]
        loss_batches = [
            torch.zeros(max_batch_size).to(local_losses) for bs in batch_sizes
        ]

        dist.all_gather(timestep_batches, local_timesteps)
        dist.all_gather(loss_batches, local_losses)

        timesteps = [
            int(x.item())
            for y, bs in zip(timestep_batches, batch_sizes)
            for x in y[:bs]
        ]
        losses = [
            float(x.item()) for y, bs in zip(loss_batches, batch_sizes) for x in y[:bs]
        ]

        self.update_with_all_losses(timesteps, losses)

    @abstractmethod
    def update_with_all_losses(self, timesteps: list[int], losses: list[float]) -> None:
        raise NotImplementedError("update_with_all_losses is not implemented")


class LossSecondMomentResampler(LossAwareSampler):
    def __init__(
        self,
        diffusion: GaussianDiffusion,
        history_per_term: int = 10,
        uniform_prob: float = 0.001,
    ) -> None:
        super().__init__()
        self._diffusion: GaussianDiffusion = diffusion
        self._history_per_term: int = history_per_term
        self._uniform_prob: float = uniform_prob
        self._loss_history: npt.NDArray[np.float64] = np.zeros(
            [diffusion.num_timesteps, history_per_term], dtype=np.float64
        )
        self._loss_counts: npt.NDArray[np.int_] = np.zeros(
            [diffusion.num_timesteps], dtype=np.int_
        )

    @override
    def weights(self) -> npt.NDArray[np.floating]:
        if not self._warm_up():
            return np.ones([self._diffusion.num_timesteps], dtype=np.float64)
        weights: npt.NDArray[np.floating] = np.sqrt(
            np.mean(self._loss_history**2, axis=-1)
        )
        weights /= np.sum(weights)
        weights *= 1 - self._uniform_prob
        weights += self._uniform_prob / len(weights)
        return weights

    @override
    def update_with_all_losses(self, timesteps: list[int], losses: list[float]) -> None:
        for t, loss in zip(timesteps, losses):
            if self._loss_counts[t] == self._history_per_term:
                # Shift out the oldest loss term.
                self._loss_history[t, :-1] = self._loss_history[t, 1:]
                self._loss_history[t, -1] = loss
            else:
                self._loss_history[t, self._loss_counts[t]] = loss
                self._loss_counts[t] += 1

    def _warm_up(self) -> bool:
        return (self._loss_counts == self._history_per_term).all()


def create_named_schedule_sampler(name: str, diffusion_model: GaussianDiffusion):
    if name == "uniform":
        return UniformSampler(diffusion_model)
    elif name == "loss-second-moment":
        return LossSecondMomentResampler(diffusion_model)
    else:
        raise NotImplementedError(f"unknown scheduler sampler: {name}")

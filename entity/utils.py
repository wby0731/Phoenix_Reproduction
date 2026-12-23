import torch
import logging
import utils.help_func as ut_help
from model.unet import UNetModel
from model.ddpm import GaussianDiffusion
from utils.data import CustomDataset
from utils.resample import LossAwareSampler, UniformSampler
from torch.utils.data import DataLoader


def train_backbone_model(
    model: UNetModel,
    diff_model: GaussianDiffusion,
    dataset: CustomDataset,
    epoch: int,
    batch_size: int,
    lr: float,
    seed: int,
    sampler: LossAwareSampler | UniformSampler,
    device: str | torch.device,
    logger: logging.Logger,
):
    model = model.train()
    model = model.to(device)

    dataset.train()
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, worker_init_fn=ut_help.worker_init, generator=torch.Generator().manual_seed(seed))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    for e in range(epoch):
        batch_index = 0
        for x_start, _ in dataloader:
            x_start = x_start.to(device)

            t, weights = sampler.sample(x_start.shape[0], device)

            losses: dict[str, torch.Tensor] = diff_model.training_losses(
                model, x_start, t
            )

            if isinstance(sampler, LossAwareSampler):
                sampler.update_with_local_losses(t, losses["loss"].detach().clone())

            loss = (losses["loss"] * weights).mean()

            if batch_index % 100 == 0:
                logger.info(
                    f"epoch {e} - batch {batch_index} - loss: {loss.item():.6f}"
                )

            optimizer.zero_grad()
            _ = loss.backward()
            _ = optimizer.step()

            batch_index += 1

    return model

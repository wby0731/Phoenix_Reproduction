import typing as T

import torch
import numpy as np
import numpy.typing as npt
import torchvision.transforms as trans
from PIL import Image

def MNIST_eval_default_settings() -> dict[str, T.Any]:
    settings: dict[str, T.Any] = {}
    settings["dataset"] = "MNIST"
    settings["dataset_path"] = "./data"
    settings["model"] = "LeNet"
    settings["model_path"] = "./param"

    settings["epoch"] = 100
    settings["batch_size"] = 64
    settings["learning_rate"] = 0.001

    settings["resume"] = False
    settings["as_final_model"] = True
    return settings


def cifar10_eval_default_settings() -> dict[str, T.Any]:
    settings: dict[str, T.Any] = {}
    settings["dataset"] = "cifar-10"
    settings["dataset_path"] = "./data"
    settings["model"] = "ResNet20"
    settings["model_path"] = "./param"

    settings["epoch"] = 200
    settings["batch_size"] = 128
    settings["learning_rate"] = 0.1

    settings["resume"] = False
    settings["as_final_model"] = True
    return settings


def image_data_mean_and_std(data: npt.NDArray[np.uint8]):
    assert len(data.shape) == 3 or len(data.shape) == 4
    
    data_normalized = data.astype(np.float64) / 255.0
    
    mean: float | list[float] | tuple[float, ...]
    std: float | list[float] | tuple[float, ...]
    if len(data.shape) == 3:
        mean = np.mean(data_normalized).tolist()
        std = np.std(data_normalized).tolist()
        mean = tuple([mean])
        std = tuple([std])
    else:
        mean= np.mean(data_normalized, axis=(0, 1, 2)).tolist()
        std = np.std(data_normalized, axis=(0, 1, 2)).tolist()
        assert isinstance(mean, list) and isinstance(std, list)
        mean = tuple(mean)
        std = tuple(std)
    
    return mean, std    


def log_softmax(x: torch.Tensor, dim: int):
    return torch.nn.functional.log_softmax(x, dim=dim)


def kl_divergence(p: torch.Tensor, p_logits: torch.Tensor, q: torch.Tensor):
    assert len(p.shape) == len(p_logits.shape) == 2
    assert len(q.shape) == 1
    
    return torch.sum(p * (log_softmax(p_logits, dim=1) - torch.log(q)[None, :]), dim=1)


def _symmetric_matrix_square_root(mat: torch.Tensor, eps: float=1e-10):
    u: torch.Tensor
    s: torch.Tensor
    vh: torch.Tensor
    
    u, s, vh = torch.linalg.svd(mat)
    
    assert isinstance(u, torch.Tensor) and isinstance(s, torch.Tensor) and isinstance(vh, torch.Tensor)
    si = torch.where(s < eps, s, torch.sqrt(s))
    
    return u @ torch.diag(si) @ vh


def trace_sqrt_product(sigma: torch.Tensor, sigma_v: torch.Tensor):
    sqrt_sigma = _symmetric_matrix_square_root(sigma)
    sqrt_a_sigmav_a = sqrt_sigma @ sigma_v @ sqrt_sigma
    return torch.trace(_symmetric_matrix_square_root(sqrt_a_sigmav_a))


def classifier_score_from_logits(logits: torch.Tensor):
    """
    Inception Score (IS)
    """
    assert len(logits.shape) == 2
    
    logits_dtype = logits.dtype
    if logits_dtype != torch.float64:
        logits = logits.to(torch.float64)
    
    p = torch.softmax(logits, dim=1)
    q = torch.mean(p, dim=0)
    kl = kl_divergence(p, logits, q)
    
    assert len(kl.shape) == 1
    
    log_score = torch.mean(kl)
    final_score = torch.exp(log_score)
    
    if logits_dtype != torch.float64:
        final_score = final_score.to(logits_dtype)
        
    return final_score


def frechet_classifier_distance_from_activations(real_activations: torch.Tensor, generated_activations: torch.Tensor): 
    """
    Frechet Inception Distance
    """
    assert len(real_activations.shape) == len(generated_activations.shape) == 2
    
    activations_dtype = real_activations.dtype
    if activations_dtype != torch.float64:
        real_activations = real_activations.to(torch.float64)
        generated_activations = generated_activations.to(torch.float64)
    
    # compute average
    m = torch.mean(real_activations, dim=0)
    m_w = torch.mean(generated_activations, dim=0)
    
    sigma = torch.cov(real_activations.T)
    sigma_w = torch.cov(generated_activations.T)
    
    sqrt_trace_component = trace_sqrt_product(sigma, sigma_w)
    
    trace = torch.trace(sigma + sigma_w) - 2.0 * sqrt_trace_component
    
    mean = torch.sum(torch.square(m - m_w))
    fid = trace + mean
    
    if activations_dtype != torch.float64:
        fid = fid.to(activations_dtype)
    
    return fid


class FIDDataset(torch.utils.data.Dataset):
    def __init__(self, images: list[Image.Image] | npt.NDArray[np.uint8], transforms: trans.Compose) -> None:
        super().__init__()
        
        self._images: list[Image.Image] | npt.NDArray[np.uint8]
        self._transforms: trans.Compose
        
        self._images = images
        self._transforms = transforms
        
    def __len__(self):
        return len(self._images)
    
    @T.override
    def __getitem__(self, index: int):
        img = self._images[index]
        if isinstance(img, np.ndarray):
            img = Image.fromarray(img)
        data = self._transforms(img)
        assert isinstance(data, torch.Tensor)
        return data

class GenerateDataset(torch.utils.data.Dataset):
    def __init__(self, images: npt.NDArray[np.uint8], transforms: trans.Compose) -> None:
        super().__init__()
        
        self._images: npt.NDArray[np.uint8]
        self._transforms: trans.Compose
        
        self._images = images
        self._transforms = transforms
        
    def __len__(self):
        return self._images.shape[0]

    @T.override
    def __getitem__(self, index: int):
        img = self._images[index]
        img = Image.fromarray(img)
        data = self._transforms(img)
        assert isinstance(data, torch.Tensor)
        return data
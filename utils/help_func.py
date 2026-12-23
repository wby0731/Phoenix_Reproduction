import os
import re
import random
import logging
import logging.handlers
import math
import pathlib

import numpy as np
import numpy.typing as npt
import torch

import utils.data as ut_data
from model.unet import UNetModel


def split_client_dataset(
    dataset: ut_data.CustomDataset, num_clients: int, non_iid: bool = False, classes_per_client: int = 2
):
    client_features: npt.NDArray[np.uint8] | list[npt.NDArray[np.uint8]]
    client_labels: npt.NDArray[np.int64] | list[npt.NDArray[np.int64]]
    client_features, client_labels = [], []

    data = dataset.data
    label = dataset.label
    num_classes = dataset.num_classes

    index = np.argsort(label)

    label = label[index]
    data = data[index]

    _, start_indices, label_counts = np.unique(
        label, return_index=True, return_counts=True
    )
    current_indices = start_indices.copy()

    if not non_iid:
        for i in range(num_clients):
            cur_client_feature, cur_client_label = [], []
            for j in range(num_classes):
                assert j < len(start_indices) and j < len(label_counts)
                if i != num_clients - 1:
                    cur_client_class_count = int(round(label_counts[j] / num_clients))
                    cur_client_feature.append(
                        data[
                            current_indices[j] : current_indices[j]
                            + cur_client_class_count
                        ]
                    )
                    cur_client_label.append(
                        label[
                            current_indices[j] : current_indices[j]
                            + cur_client_class_count
                        ]
                    )
                    current_indices[j] += cur_client_class_count
                else:
                    cur_client_feature.append(
                        data[current_indices[j] : start_indices[j] + label_counts[j]]
                    )
                    cur_client_label.append(
                        label[current_indices[j] : start_indices[j] + label_counts[j]]
                    )

            cur_client_feature = np.concatenate(cur_client_feature)
            cur_client_label = np.concatenate(cur_client_label)

            client_features.append(cur_client_feature)
            client_labels.append(cur_client_label)
    else:
        class_split = np.tile(
            np.arange(num_classes),
            int(math.ceil(num_clients * classes_per_client / num_classes)),
        )[: num_clients * classes_per_client]
        np.random.shuffle(class_split)

        class_index, class_counts = np.unique(class_split, return_counts=True)
        class_split_dict = dict(zip(class_index.tolist(), class_counts.tolist()))

        class_split = class_split.reshape(num_clients, classes_per_client)
        for i in range(num_clients):
            cur_client_feature, cur_client_label = [], []
            for c_index in class_split[i]:
                cur_client_class_count = int(
                    math.ceil(label_counts[c_index] / class_split_dict[c_index])
                )
                end_index = min(
                    current_indices[c_index].tolist() + cur_client_class_count,
                    start_indices[c_index].tolist() + label_counts[c_index],
                )
                cur_client_feature.append(data[current_indices[c_index] : end_index])
                cur_client_label.append(label[current_indices[c_index] : end_index])

            cur_client_feature = np.concatenate(cur_client_feature)
            cur_client_label = np.concatenate(cur_client_label)

            client_features.append(cur_client_feature)
            client_labels.append(cur_client_label)

    client_datasets: list[ut_data.CustomDataset] = []
    for client_feature, client_label in zip(client_features, client_labels):
        client_dataset = ut_data.CustomDataset(client_feature, client_label, dataset.image_inform, dataset.num_classes, dataset.train_transform, dataset.test_transform)
        client_datasets.append(client_dataset)
        
        # labels, label_counts = np.unique(client_dataset.label, return_counts=True)
        # print(labels, label_counts)
    
    return client_datasets


def split_server_client_dataset(
    original_dataset: ut_data.MyDataset, server_beta: float
):
    server_fraction = server_beta / (1 + server_beta)
    server_dataset_length = int(round(len(original_dataset) * server_fraction))

    if not original_dataset.is_trained:
        original_dataset.train()

    original_data: npt.NDArray[np.uint8] = original_dataset.data
    original_label: npt.NDArray[np.int64] = original_dataset.label

    sorted_index = np.argsort(original_label)
    original_label = original_label[sorted_index]
    original_data = original_data[sorted_index]

    _, start_indices, label_counts = np.unique(
        original_label, return_index=True, return_counts=True
    )
    current_indices = start_indices.copy()

    server_part_data: list[npt.NDArray[np.uint8]] | npt.NDArray[np.uint8] = []
    server_part_label: (
        list[npt.NDArray[np.int64]] | npt.NDArray[np.int64]
    ) = []

    num_classes = original_dataset.num_classes
    for i in range(num_classes):
        if i != num_classes - 1:
            cur_server_label_count = int(round(label_counts[i] * server_fraction))
            server_part_data.append(
                original_data[
                    current_indices[i] : current_indices[i] + cur_server_label_count
                ]
            )
            server_part_label.append(
                original_label[
                    current_indices[i] : current_indices[i] + cur_server_label_count
                ]
            )
            current_indices[i] += cur_server_label_count
        else:
            cur_server_data_count = np.sum([val.shape[0] for val in server_part_data])
            remaining_data_count = server_dataset_length - cur_server_data_count
            assert (
                current_indices[i] + remaining_data_count
                < start_indices[i] + label_counts[i]
            )
            server_part_data.append(
                original_data[
                    current_indices[i] : current_indices[i] + remaining_data_count
                ]
            )
            server_part_label.append(
                original_label[
                    current_indices[i] : current_indices[i] + remaining_data_count
                ]
            )
            current_indices[i] += remaining_data_count

    server_part_data = np.concatenate(server_part_data)
    server_part_label = np.concatenate(server_part_label)

    client_part_data: list[npt.NDArray[np.uint8]] | npt.NDArray[np.uint8] = []
    client_part_label: (
        list[npt.NDArray[np.int64]] | npt.NDArray[np.int64]
    ) = []

    for i in range(num_classes):
        client_part_data.append(
            original_data[current_indices[i] : start_indices[i] + label_counts[i]]
        )
        client_part_label.append(
            original_label[current_indices[i] : start_indices[i] + label_counts[i]]
        )

    client_part_data = np.concatenate(client_part_data)
    client_part_label = np.concatenate(client_part_label)

    server_part_dataset = ut_data.CustomDataset(
        server_part_data,
        server_part_label,
        original_dataset.image_inform,
        original_dataset.num_classes,
        original_dataset.train_transform,
        original_dataset.test_transform,
    )
    client_part_dataset = ut_data.CustomDataset(
        client_part_data,
        client_part_label,
        original_dataset.image_inform,
        original_dataset.num_classes,
        original_dataset.train_transform,
        original_dataset.test_transform,
    )

    assert len(server_part_dataset) + len(client_part_dataset) == len(original_dataset)
    return server_part_dataset, client_part_dataset


def find_personalized_layer(
    model: UNetModel, num_channel_multi: int, num_res_blocks: int, num_pl_layer: int = 1
):
    assert num_pl_layer <= num_channel_multi

    num_basic_block = num_pl_layer * (num_res_blocks + 1)
    start_index = len(model.output_blocks) - num_basic_block
    valid_parameter_keys: list[str] = []

    all_parameter_keys = [key for key, _ in model.named_parameters()]

    for i in range(len(all_parameter_keys)):
        if (
            all_parameter_keys[i].startswith("_output_blocks")
            and int(all_parameter_keys[i].split(".")[1]) == start_index
        ):
            valid_parameter_keys.extend(all_parameter_keys[i:])
            break

    return start_index, valid_parameter_keys


def get_logger(
    name: str, log_path: str | pathlib.Path = pathlib.Path("./logs"), level=logging.INFO
):
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if isinstance(log_path, str):
        log_path = pathlib.Path(log_path)

    if not log_path.exists():
        log_path.mkdir(exist_ok=True, parents=True)

    formatter = logging.Formatter("%(name)s - %(levelname)s - %(message)s")
    file_handler = logging.handlers.RotatingFileHandler(
        log_path / f"{name}.log",
        maxBytes=10 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    return logger


def calculate_parameter_size(model: torch.nn.Module):
    model_size: int = 0
    for param in model.parameters():
        model_size += np.prod(param.shape).tolist()

    return model_size


def model_parameter_file_name(model_name: str, model_size: int, num_clients: int, *args, **kwargs):
    model_param_file_name = f"{model_name}_{model_size}_N_{num_clients}"
    
    for arg in args:
        arg_str = f"{arg}"
        model_param_file_name += f"_{re.sub(r'[^a-zA-Z0-9]+', '-', arg_str).strip('-')}"
    
    for _, value in kwargs.items():
        value_str = f"{value}"
        model_param_file_name += f"_{re.sub(r'[^a-zA-Z0-9]+', '-', value_str).strip('-')}"
    
    model_param_file_name = model_param_file_name.strip("_")
    return model_param_file_name


def set_seed(seed: int):
    random.seed(seed)
    
    os.environ["PYTHONHASHSEED"] = str(seed)
    
    np.random.seed(seed)
    
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
def worker_init(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_id)
    random.seed(worker_seed)
    
def repeat_channels(x: torch.Tensor):
    return x.repeat(3, 1, 1)
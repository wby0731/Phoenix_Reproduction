import pathlib
import pickle
import struct
import typing as T

import numpy as np
import numpy.typing as npt
import torch
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset
from typing_extensions import override

MAX_BETA = 0.25


class MyDataset(Dataset):
    @property
    def image_inform(self) -> tuple[int, int, int]:
        raise NotImplementedError("")

    @property
    def num_classes(self) -> int:
        raise NotImplementedError("")

    @property
    def data(self) -> npt.NDArray[np.uint8]:
        raise NotImplementedError("")

    @property
    def label(self) -> npt.NDArray[np.int64]:
        raise NotImplementedError("")

    @property
    def is_trained(self) -> bool:
        raise NotImplementedError("")

    @property
    def train_transform(self) -> transforms.Compose:
        raise NotImplementedError("")

    @property
    def test_transform(self) -> transforms.Compose:
        raise NotImplementedError("")

    def train(self) -> None:
        raise NotImplementedError("")

    def test(self) -> None:
        raise NotImplementedError("")

    def __len__(self) -> int:
        raise NotImplementedError("")

    def __getitem__(self, index: int | slice | npt.NDArray[np.uint | np.int_] | T.Any):
        raise NotImplementedError("")


class CustomDataset(MyDataset):
    def __init__(
        self,
        data: npt.NDArray[np.uint8],
        label: npt.NDArray[np.int64],
        image_inform: tuple[int, int, int],
        num_classes: int,
        train_transform: transforms.Compose,
        test_transform: transforms.Compose,
        is_trained: bool = True,
    ) -> None:
        super().__init__()
        self._data: npt.NDArray[np.uint8] = data
        self._label: npt.NDArray[np.int64] = label
        self._image_inform: tuple[int, int, int] = image_inform
        self._num_classes: int = num_classes
        self._is_trained: bool = is_trained

        assert train_transform is not None
        self._train_transform: transforms.Compose = train_transform

        assert test_transform is not None
        self._test_transform: transforms.Compose = test_transform

    @property
    def image_inform(self):
        return self._image_inform

    @property
    def num_classes(self):
        return self._num_classes

    @property
    def data(self):
        return self._data

    @property
    def label(self):
        return self._label

    @property
    def train_transform(self):
        return self._train_transform

    @property
    def test_transform(self):
        return self._test_transform

    @property
    def is_trained(self):
        return self._is_trained

    def train(self):
        self._is_trained = True

    def test(self):
        self._is_trained = False

    def __len__(self):
        return len(self._label)

    @override
    def __getitem__(self, index: int | slice | T.Any):
        if isinstance(index, int):
            return self._get_one_item(index)
        elif isinstance(index, slice):
            data, label = [], []
            for i in range(*index.indices(len(self))):
                dt, lbl = self._get_one_item(i)
                data.append(dt)
                label.append(lbl)

            data = torch.stack(data)
            label = torch.tensor(label)
            return data, label
        else:
            raise TypeError(f"unknown index type: {type(index)}")

    def _get_one_item(self, index: int):
        assert 0 <= index < len(self)
        data, label = self._data[index], int(self._label[index])

        img = Image.fromarray(data)
        if self._is_trained:
            data = self._train_transform(img)
        else:
            data = self._test_transform(img)
        return data, label


class ServerDataset:
    def __init__(self, beta: float, alpha: float, server_part: CustomDataset) -> None:
        assert 0.025 <= beta <= MAX_BETA
        assert 0 <= alpha <= 1

        self._alpha: float = alpha
        self._beta: float = beta
        self._server_part: CustomDataset = server_part

    @property
    def server_part(self):
        return self._server_part

    def global_shared_data(self):
        fraction = self._beta / MAX_BETA

        server_part_data = self._server_part.data
        server_part_label = self._server_part.label

        sorted_index = np.argsort(server_part_label)
        server_part_data = server_part_data[sorted_index]
        server_part_label = server_part_label[sorted_index]

        _, start_index, class_counts = np.unique(
            server_part_label, return_index=True, return_counts=True
        )

        desired_counts = np.round(class_counts * fraction).astype(np.int32)

        gs_data: list[npt.NDArray[np.uint8]] | npt.NDArray[np.uint8]
        gs_label: list[npt.NDArray[np.int64]] | npt.NDArray[np.int64]
        gs_data, gs_label = [], []

        for start_idx, desired_count in zip(start_index, desired_counts):
            gs_data.append(server_part_data[start_idx : start_idx + desired_count])
            gs_label.append(server_part_label[start_idx : start_idx + desired_count])

        gs_data = np.concatenate(gs_data)
        gs_label = np.concatenate(gs_label)
        return CustomDataset(
            gs_data,
            gs_label,
            self._server_part.image_inform,
            self._server_part.num_classes,
            self._server_part.train_transform,
            self._server_part.test_transform,
        )

    def shared_data_for_client(self):
        gs_dataset = self.global_shared_data()

        gs_data, gs_label = gs_dataset.data, gs_dataset.label

        sorted_index = np.argsort(gs_label)
        gs_data = gs_data[sorted_index]
        gs_label = gs_label[sorted_index]

        _, start_index, class_counts = np.unique(
            gs_label, return_index=True, return_counts=True
        )
        desired_counts = np.round(class_counts * self._alpha).astype(np.int32)

        shared_data, shared_label = [], []
        for start_idx, desired_count in zip(start_index, desired_counts):
            shared_data.append(gs_data[start_idx : start_idx + desired_count])
            shared_label.append(gs_label[start_idx : start_idx + desired_count])

        shared_data = np.concatenate(shared_data)
        shared_label = np.concatenate(shared_label)
        return CustomDataset(
            shared_data,
            shared_label,
            gs_dataset.image_inform,
            gs_dataset.num_classes,
            gs_dataset.train_transform,
            gs_dataset.test_transform,
        )


class ClientDataset:
    def __init__(self, custom_dataset: CustomDataset) -> None:
        self._dataset: CustomDataset = custom_dataset

    @property
    def dataset(self):
        return self._dataset

    def train(self):
        self._dataset.train()

    def test(self):
        self._dataset.test()

    def combine_shared_dataset(self, shared_dataset: CustomDataset):
        self_data, self_label = self._dataset.data, self._dataset.label
        shared_data, shared_label = shared_dataset.data, shared_dataset.label

        self._dataset = CustomDataset(
            np.concatenate([self_data, shared_data]),
            np.concatenate([self_label, shared_label]),
            self._dataset.image_inform,
            self._dataset.num_classes,
            self._dataset.train_transform,
            self._dataset.test_transform,
        )


class GeneratedDataset(Dataset[torch.Tensor]):
    def __init__(
        self, image_tensors: torch.Tensor, transform: transforms.Compose
    ) -> None:
        super().__init__()
        self._images: npt.NDArray[np.uint8 | np.floating] = (
            image_tensors.detach().clone().cpu().numpy()
        )
        self._tranform: transforms.Compose = transform
        self._init_image()

    def _init_image(self):
        self._images = self._images.clip(-1.0, 1.0)
        self._images = (self._images + 1) / 2 * 255
        self._images = self._images.astype(np.uint8)
        self._images = np.transpose(self._images, [0, 2, 3, 1])

        if self._images.shape[-1] == 1:
            self._images = self._images.squeeze()

    def __len__(self):
        return self._images.shape[0]

    @override
    def __getitem__(self, index: int | slice | T.Any):
        if isinstance(index, int):
            data = self._get_one_item(index)
            return data
        elif isinstance(index, slice):
            data: list[torch.Tensor] | torch.Tensor = []
            for i in range(*index.indices(len(self))):
                dt = self._get_one_item(i)
                data.append(dt)
            data = torch.stack(data)
            return data
        else:
            raise ValueError(f"unknown index type: {type(index)}")

    def _get_one_item(self, index: int) -> torch.Tensor:
        data: T.Any = self._images[index]

        img = Image.fromarray(data)
        data = self._tranform(img)
        return data


class MNIST(MyDataset):
    def __init__(
        self,
        path: str | pathlib.Path,
        is_train: bool = True,
        train_transform: transforms.Compose | None = None,
        test_transform: transforms.Compose | None = None,
    ) -> None:
        super().__init__()

        self._path: str | pathlib.Path = path
        self._num_classes: int = 10
        self._image_inform: tuple[int, int, int] = (1, 28, 28)
        self._is_trained: bool = is_train

        self._train_data: npt.NDArray[np.uint8]
        self._train_label: npt.NDArray[np.int64]
        self._test_data: npt.NDArray[np.uint8]
        self._test_label: npt.NDArray[np.int64]

        self._train_data, self._train_label = self._read_train_data()
        self._test_data, self._test_label = self._read_test_data()

        if train_transform is None:
            self._train_transform: transforms.Compose = transforms.Compose(
                [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
            )
        else:
            self._train_transform = train_transform

        if test_transform is None:
            self._test_transform: transforms.Compose = transforms.Compose(
                [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
            )
        else:
            self._test_transform = test_transform

    def _read_train_data(self):
        data_path = pathlib.Path(self._path, "MNIST", "train-images-idx3-ubyte")
        label_path = pathlib.Path(self._path, "MNIST", "train-labels-idx1-ubyte")

        with open(data_path, "rb") as file:
            _, num, row, col = struct.unpack(">IIII", file.read(16))
            data: npt.NDArray[np.uint8] = np.fromfile(file, dtype=np.uint8).reshape(
                num, row, col
            )

        with open(label_path, "rb") as file:
            _, num = struct.unpack(">II", file.read(8))
            label = np.fromfile(file, dtype=np.uint8).reshape((num,)).astype(np.int64)

        return data, label

    def _read_test_data(self):
        data_path = pathlib.Path(self._path, "MNIST", "t10k-images-idx3-ubyte")
        label_path = pathlib.Path(self._path, "MNIST", "t10k-labels-idx1-ubyte")

        with open(data_path, "rb") as file:
            _, num, row, col = struct.unpack(">IIII", file.read(16))
            data = np.fromfile(file, dtype=np.uint8).reshape(num, row, col)

        with open(label_path, "rb") as file:
            _, num = struct.unpack(">II", file.read(8))
            label = np.fromfile(file, dtype=np.uint8).reshape((num,)).astype(np.int64)

        return data, label

    @property
    def data(self):
        if self._is_trained:
            return self._train_data
        else:
            return self._test_data

    @property
    def label(self):
        if self._is_trained:
            return self._train_label
        else:
            return self._test_label

    @property
    def is_trained(self):
        return self._is_trained

    @property
    def image_inform(self):
        return self._image_inform

    @property
    def num_classes(self):
        return self._num_classes

    @property
    def train_transform(self):
        return self._train_transform

    @property
    def test_transform(self):
        return self._test_transform

    def train(self):
        self._is_trained = True

    def test(self):
        self._is_trained = False

    def __len__(self):
        if self._is_trained:
            return self._train_label.shape[0]
        else:
            return self._test_label.shape[0]

    @override
    def __getitem__(self, index: int | slice | T.Any):
        if isinstance(index, int):
            return self._get_one_item(index)
        elif isinstance(index, slice):
            data, label = [], []
            for i in range(*index.indices(len(self))):
                dt, lbl = self._get_one_item(i)
                data.append(dt)
                label.append(lbl)

            data = torch.stack(data)
            return data, label
        else:
            raise TypeError(f"index is invalid: {type(index)}")

    def _get_one_item(self, index: int):
        if self._is_trained:
            assert index >= 0 and index < self._train_data.shape[0]
            data, label = self._train_data[index], int(self._train_label[index])
        else:
            assert index >= 0 and index < self._test_data.shape[0]
            data, label = self._test_data[index], int(self._test_label[index])

        img = Image.fromarray(data)
        if self._is_trained:
            data = self._train_transform(img)
        else:
            data = self._test_transform(img)
        return data, label


class Cifar10(MyDataset):
    def __init__(
        self,
        path: str | pathlib.Path,
        is_train: bool = True,
        train_transform: transforms.Compose | None = None,
        test_transform: transforms.Compose | None = None,
    ) -> None:
        super().__init__()

        self._path: str | pathlib.Path = path
        self._num_classes: int = 10
        self._image_inform: tuple[int, int, int] = (3, 32, 32)
        self._is_trained: bool = is_train

        self._train_data: npt.NDArray[np.uint8]
        self._train_label: npt.NDArray[np.int64]
        self._test_data: npt.NDArray[np.uint8]
        self._test_label: npt.NDArray[np.int64]
        self._train_data, self._train_label = self._read_train_data()
        self._test_data, self._test_label = self._read_test_data()

        if train_transform is None:
            self._train_transform: transforms.Compose = transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
                ]
            )
        else:
            self._train_transform = train_transform

        if test_transform is None:
            self._test_transform: transforms.Compose = transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010)
                    ),
                ]
            )
        else:
            self._test_transform = test_transform

    def _read_train_data(self):
        dataset_path = pathlib.Path(self._path, "cifar-10")

        data, label = [], []
        for i in range(1, 6):
            with open(dataset_path / f"data_batch_{i}", "rb") as file:
                origin_data = pickle.load(file, encoding="bytes")
            data.append(origin_data[b"data"])
            label.append(origin_data[b"labels"])

        data = np.concatenate(data)
        data = data.reshape(-1, *self._image_inform).transpose(0, 2, 3, 1)

        label = np.concatenate(label)

        return data, label

    def _read_test_data(self):
        dataset_path = pathlib.Path(self._path, "cifar-10")

        with open(dataset_path / "test_batch", "rb") as file:
            origin_data = pickle.load(file, encoding="bytes")

        data = origin_data[b"data"]
        label = origin_data[b"labels"]

        data = data.reshape(-1, *self._image_inform).transpose(0, 2, 3, 1)

        label = np.array(label, dtype=np.int64)
        return data, label

    @property
    def num_classes(self):
        return self._num_classes

    @property
    def data(self):
        if self._is_trained:
            return self._train_data
        else:
            return self._test_data

    @property
    def label(self):
        if self._is_trained:
            return self._train_label
        else:
            return self._test_label

    @property
    def image_inform(self):
        return self._image_inform

    @property
    def is_trained(self):
        return self._is_trained

    @property
    def train_transform(self):
        return self._train_transform

    @property
    def test_transform(self):
        return self._test_transform

    def train(self):
        self._is_trained = True

    def test(self):
        self._is_trained = False

    def __len__(self):
        if self._is_trained:
            return self._train_label.shape[0]
        else:
            return self._test_label.shape[0]

    def __getitem__(self, index: int | slice | T.Any):
        if isinstance(index, int):
            return self._get_one_item(index)
        elif isinstance(index, slice):
            data, label = [], []
            for i in range(*index.indices(len(self))):
                dt, lbl = self._get_one_item(i)
                data.append(dt)
                label.append(lbl)

            data = torch.stack(data)
            label = torch.tensor(label)
            return data, label
        else:
            raise TypeError(f"unknown index type: {type(index)}")

    def _get_one_item(self, index: int):
        if self._is_trained:
            assert index >= 0 and index < len(self)
            data, label = self._train_data[index], int(self._train_label[index])
        else:
            assert index >= 0 and index < len(self)
            data, label = self._test_data[index], int(self._test_label[index])

        img = Image.fromarray(data)

        if self._is_trained:
            data = self._train_transform(img)
        else:
            data = self._test_transform(img)

        return data, label


class EMNIST_MNIST(MyDataset):
    def __init__(
        self,
        path: str | pathlib.Path,
        is_train: bool = True,
        train_transform: transforms.Compose | None = None,
        test_transform: transforms.Compose | None = None,
    ) -> None:
        super().__init__()

        self._path: str | pathlib.Path = path
        self._num_classes: int = 10
        self._image_inform: tuple[int, int, int] = (1, 28, 28)
        self._is_trained: bool = is_train

        self._train_data: npt.NDArray[np.uint8]
        self._train_label: npt.NDArray[np.int64]
        self._test_data: npt.NDArray[np.uint8]
        self._test_label: npt.NDArray[np.int64]

        self._train_data, self._train_label = self._read_train_data()
        self._test_data, self._test_label = self._read_test_data()

        if train_transform is None:
            self._train_transform: transforms.Compose = transforms.Compose(
                [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
            )
        else:
            self._train_transform = train_transform

        if test_transform is None:
            self._test_transform: transforms.Compose = transforms.Compose(
                [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
            )
        else:
            self._test_transform = test_transform

    def _read_train_data(self):
        data_path = pathlib.Path(
            self._path, "EMNIST_MNIST", "emnist-mnist-train-images-idx3-ubyte"
        )
        label_path = pathlib.Path(
            self._path, "EMNIST_MNIST", "emnist-mnist-train-labels-idx1-ubyte"
        )

        with open(data_path, "rb") as file:
            _, num, row, col = struct.unpack(">IIII", file.read(16))
            data = (
                np.fromfile(file, dtype=np.uint8)
                .reshape(num, row, col)
                .transpose(0, 2, 1)
            )

        with open(label_path, "rb") as file:
            _, num = struct.unpack(">II", file.read(8))
            label = np.fromfile(file, dtype=np.uint8).reshape((num,)).astype(np.int64)

        return data, label

    def _read_test_data(self):
        data_path = pathlib.Path(
            self._path, "EMNIST_MNIST", "emnist-mnist-test-images-idx3-ubyte"
        )
        label_path = pathlib.Path(
            self._path, "EMNIST_MNIST", "emnist-mnist-test-labels-idx1-ubyte"
        )

        with open(data_path, "rb") as file:
            _, num, row, col = struct.unpack(">IIII", file.read(16))
            data = (
                np.fromfile(file, dtype=np.uint8)
                .reshape(num, row, col)
                .transpose(0, 2, 1)
            )

        with open(label_path, "rb") as file:
            _, num = struct.unpack(">II", file.read(8))
            label = np.fromfile(file, dtype=np.uint8).reshape((num,)).astype(np.int64)

        return data, label

    @property
    def data(self):
        if self._is_trained:
            return self._train_data
        else:
            return self._test_data

    @property
    def label(self):
        if self._is_trained:
            return self._train_label
        else:
            return self._test_label

    @property
    def is_trained(self):
        return self._is_trained

    @property
    def image_inform(self):
        return self._image_inform

    @property
    def num_classes(self):
        return self._num_classes

    @property
    def train_transform(self):
        return self._train_transform

    @property
    def test_transform(self):
        return self._test_transform

    def train(self):
        self._is_trained = True

    def test(self):
        self._is_trained = False

    def __len__(self):
        if self._is_trained:
            return self._train_label.shape[0]
        else:
            return self._test_label.shape[0]

    def __getitem__(self, index: int | slice | T.Any):
        if isinstance(index, int):
            return self._get_one_item(index)
        elif isinstance(index, slice):
            data, label = [], []
            for i in range(*index.indices(len(self))):
                dt, lbl = self._get_one_item(i)
                data.append(dt)
                label.append(lbl)

            data = torch.stack(data)
            label = torch.tensor(label, dtype=torch.long)
            return data, label
        else:
            raise TypeError(f"index is invalid: {type(index)}")

    def _get_one_item(self, index: int):
        if self._is_trained:
            assert index >= 0 and index < self._train_data.shape[0]
            data, label = self._train_data[index], int(self._train_label[index])
        else:
            assert index >= 0 and index < self._test_data.shape[0]
            data, label = self._test_data[index], int(self._test_label[index])

        img = Image.fromarray(data)
        if self._is_trained:
            data = self._train_transform(img)
        else:
            data = self._test_transform(img)
        return data, label


class EMNIST_Digits(MyDataset):
    def __init__(
        self,
        path: str | pathlib.Path,
        is_train: bool = True,
        train_transform: transforms.Compose | None = None,
        test_transform: transforms.Compose | None = None,
    ) -> None:
        super().__init__()

        self._path: str | pathlib.Path = path
        self._num_classes: int = 10
        self._image_inform: tuple[int, int, int] = (1, 28, 28)
        self._is_trained: bool = is_train

        self._train_data: npt.NDArray[np.uint8]
        self._train_label: npt.NDArray[np.int64]
        self._test_data: npt.NDArray[np.uint8]
        self._test_label: npt.NDArray[np.int64]

        self._train_data, self._train_label = self._read_train_data()
        self._test_data, self._test_label = self._read_test_data()

        if train_transform is None:
            self._train_transform: transforms.Compose = transforms.Compose(
                [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
            )
        else:
            self._train_transform = train_transform

        if test_transform is None:
            self._test_transform: transforms.Compose = transforms.Compose(
                [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
            )
        else:
            self._test_transform = test_transform

    def _read_train_data(self):
        data_path = pathlib.Path(
            self._path, "EMNIST_Digits", "emnist-digits-train-images-idx3-ubyte"
        )
        label_path = pathlib.Path(
            self._path, "EMNIST_Digits", "emnist-digits-train-labels-idx1-ubyte"
        )

        with open(data_path, "rb") as file:
            _, num, row, col = struct.unpack(">IIII", file.read(16))
            data = np.fromfile(file, dtype=np.uint8).reshape(num, row, col)

        with open(label_path, "rb") as file:
            _, num = struct.unpack(">II", file.read(8))
            label = np.fromfile(file, dtype=np.uint8).reshape((num,)).astype(np.int64)

        return data, label

    def _read_test_data(self):
        data_path = pathlib.Path(
            self._path, "EMNIST_Digits", "emnist-digits-test-images-idx3-ubyte"
        )
        label_path = pathlib.Path(
            self._path, "EMNIST_Digits", "emnist-digits-test-labels-idx1-ubyte"
        )

        with open(data_path, "rb") as file:
            _, num, row, col = struct.unpack(">IIII", file.read(16))
            data = np.fromfile(file, dtype=np.uint8).reshape(num, row, col)

        with open(label_path, "rb") as file:
            _, num = struct.unpack(">II", file.read(8))
            label = np.fromfile(file, dtype=np.uint8).reshape((num,)).astype(np.int64)

        return data, label

    @property
    def data(self):
        if self._is_trained:
            return self._train_data
        else:
            return self._test_data

    @property
    def label(self):
        if self._is_trained:
            return self._train_label
        else:
            return self._test_label

    @property
    def is_trained(self):
        return self._is_trained

    @property
    def image_inform(self):
        return self._image_inform

    @property
    def num_classes(self):
        return self._num_classes

    @property
    def train_transform(self):
        return self._train_transform

    @property
    def test_transform(self):
        return self._test_transform

    def train(self):
        self._is_trained = True

    def test(self):
        self._is_trained = False

    def __len__(self):
        if self._is_trained:
            return self._train_label.shape[0]
        else:
            return self._test_label.shape[0]

    def __getitem__(self, index: int | slice | T.Any):
        if isinstance(index, int):
            return self._get_one_item(index)
        elif isinstance(index, slice):
            data, label = [], []
            for i in range(*index.indices(len(self))):
                dt, lbl = self._get_one_item(i)
                data.append(dt)
                label.append(lbl)

            data = torch.stack(data)
            label = torch.tensor(label, dtype=torch.long)
            return data, label
        else:
            raise TypeError(f"index is invalid: {type(index)}")

    def _get_one_item(self, index: int):
        if self._is_trained:
            assert index >= 0 and index < self._train_data.shape[0]
            data, label = self._train_data[index], int(self._train_label[index])
        else:
            assert index >= 0 and index < self._test_data.shape[0]
            data, label = self._test_data[index], int(self._test_label[index])

        img = Image.fromarray(data)
        if self._is_trained:
            data = self._train_transform(img)
        else:
            data = self._test_transform(img)
        return data, label


class EMNIST_Letters(MyDataset):
    def __init__(
        self,
        path: str | pathlib.Path,
        is_train: bool = True,
        train_transform: transforms.Compose | None = None,
        test_transform: transforms.Compose | None = None,
    ) -> None:
        super().__init__()

        self._path: str | pathlib.Path = path
        self._num_classes: int = 26
        self._image_inform: tuple[int, int, int] = (1, 28, 28)
        self._is_trained: bool = is_train

        self._train_data: npt.NDArray[np.uint8]
        self._train_label: npt.NDArray[np.int64]
        self._test_data: npt.NDArray[np.uint8]
        self._test_label: npt.NDArray[np.int64]

        self._train_data, self._train_label = self._read_train_data()
        self._test_data, self._test_label = self._read_test_data()

        if train_transform is None:
            self._train_transform: transforms.Compose = transforms.Compose(
                [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
            )
        else:
            self._train_transform = train_transform

        if test_transform is None:
            self._test_transform: transforms.Compose = transforms.Compose(
                [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
            )
        else:
            self._test_transform = test_transform

    def _read_train_data(self):
        data_path = pathlib.Path(
            self._path, "EMNIST_Letters", "emnist-letters-train-images-idx3-ubyte"
        )
        label_path = pathlib.Path(
            self._path, "EMNIST_Letters", "emnist-letters-train-labels-idx1-ubyte"
        )

        with open(data_path, "rb") as file:
            _, num, row, col = struct.unpack(">IIII", file.read(16))
            data = np.fromfile(file, dtype=np.uint8).reshape(num, row, col)

        with open(label_path, "rb") as file:
            _, num = struct.unpack(">II", file.read(8))
            label = np.fromfile(file, dtype=np.uint8).reshape((num,)).astype(np.int64)

        return data, label

    def _read_test_data(self):
        data_path = pathlib.Path(
            self._path, "EMNIST_Letters", "emnist-letters-test-images-idx3-ubyte"
        )
        label_path = pathlib.Path(
            self._path, "EMNIST_Letters", "emnist-letters-test-labels-idx1-ubyte"
        )

        with open(data_path, "rb") as file:
            _, num, row, col = struct.unpack(">IIII", file.read(16))
            data = np.fromfile(file, dtype=np.uint8).reshape(num, row, col)

        with open(label_path, "rb") as file:
            _, num = struct.unpack(">II", file.read(8))
            label = np.fromfile(file, dtype=np.uint8).reshape((num,)).astype(np.int64)

        return data, label

    @property
    def data(self):
        if self._is_trained:
            return self._train_data
        else:
            return self._test_data

    @property
    def label(self):
        if self._is_trained:
            return self._train_label
        else:
            return self._test_label

    @property
    def is_trained(self):
        return self._is_trained

    @property
    def image_inform(self):
        return self._image_inform

    @property
    def num_classes(self):
        return self._num_classes

    @property
    def train_transform(self):
        return self._train_transform

    @property
    def test_transform(self):
        return self._test_transform

    def train(self):
        self._is_trained = True

    def test(self):
        self._is_trained = False

    def __len__(self):
        if self._is_trained:
            return self._train_label.shape[0]
        else:
            return self._test_label.shape[0]

    def __getitem__(self, index: int | slice | T.Any):
        if isinstance(index, int):
            return self._get_one_item(index)
        elif isinstance(index, slice):
            data, label = [], []
            for i in range(*index.indices(len(self))):
                dt, lbl = self._get_one_item(i)
                data.append(dt)
                label.append(lbl)

            data = torch.stack(data)
            label = torch.tensor(label, dtype=torch.long)
            return data, label
        else:
            raise TypeError(f"index is invalid: {type(index)}")

    def _get_one_item(self, index: int):
        if self._is_trained:
            assert index >= 0 and index < self._train_data.shape[0]
            data, label = self._train_data[index], int(self._train_label[index])
        else:
            assert index >= 0 and index < self._test_data.shape[0]
            data, label = self._test_data[index], int(self._test_label[index])

        img = Image.fromarray(data)
        if self._is_trained:
            data = self._train_transform(img)
        else:
            data = self._test_transform(img)
        return data, label


if __name__ == "__main__":
    path = "./data"

    dataset = Cifar10(path)

    print(np.min(dataset.label), np.max(dataset.label))

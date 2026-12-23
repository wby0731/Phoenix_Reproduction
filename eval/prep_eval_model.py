import json
import torch
import pathlib
import argparse
import typing as T

import numpy as np

import utils.data as ut_data
import eval.eval_utils as ev_utils
import sklearn.metrics as skm

from torch import nn
import torchvision.transforms as transforms
from eval.eval_utils import MNIST_eval_default_settings, cifar10_eval_default_settings
from eval.model import LeNet, ResNet20
from torch.utils.data import DataLoader
from utils.help_func import get_logger


def train_eval_model(config: dict[str, T.Any]):
    dataset_name: str = config["dataset"]
    dataset_path: str = config["dataset_path"]

    model_name: str = config["model"]
    model_path: str = config["model_path"]

    epoch: int = config["epoch"]
    batch_size: int = config["batch_size"]
    learning_rate: float = config["learning_rate"]

    resume: bool = config["resume"]
    as_final_model: bool = config["as_final_model"]

    if dataset_name == "MNIST":
        transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
        )
        dataset = ut_data.MNIST(pathlib.Path(dataset_path), train_transform=transform)
    elif dataset_name == "EMNIST-MNIST":
        dataset = ut_data.EMNIST_MNIST(dataset_path)
        mean, std = ev_utils.image_data_mean_and_std(dataset.data)
        train_transforms = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)]
        )
        dataset = ut_data.EMNIST_MNIST(dataset_path, train_transform=train_transforms)
    elif dataset_name == "cifar-10":
        transform = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(
                    (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
                ),
            ]
        )
        dataset = ut_data.Cifar10(pathlib.Path(dataset_path), train_transform=transform)
    else:
        raise ValueError(f"unknown dataset: {dataset_name}")

    if model_name == "LeNet":
        assert isinstance(dataset, (ut_data.MNIST, ut_data.EMNIST_MNIST))
        model = LeNet(dataset.image_inform, dataset.num_classes)
    elif model_name == "ResNet20":
        assert isinstance(dataset, ut_data.Cifar10)
        model = ResNet20(dataset.image_inform, dataset.num_classes)
    else:
        raise ValueError(f"unknown model: {model_name}")

    logger = get_logger(f"train_{model_name}_{dataset_name}")

    model_file_path = pathlib.Path(model_path)
    if not model_file_path.exists():
        model_file_path.mkdir(exist_ok=True, parents=True)

    model_file_name = (
        f"{model_name}_{dataset_name}_{epoch}_{batch_size}_{learning_rate}.pth"
    )

    found_model_dict = False
    if (model_file_path / model_file_name).exists():
        model_dict = torch.load(model_file_path / model_file_name)
        model.load_state_dict(model_dict)
        found_model_dict = True
    else:
        model_file_name = f"{model_name}_{dataset_name}.pth"
        if (model_file_path / model_file_name).exists():
            model_dict = torch.load(model_file_path / model_file_name)
            model.load_state_dict(model_dict)
            found_model_dict = True

    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    dataset.train()
    
    if not resume and found_model_dict:
        model = model.to(device)
        result = _test(model, dataset, device)
        result_path = pathlib.Path("./eval/results")
        if not result_path.exists():
            result_path.mkdir(exist_ok=True, parents=True)
        json.dump(result, open(result_path / f"{dataset_name}.json", mode="w"), indent=2)
        return

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    if dataset_name == "MNIST" or dataset_name == "EMNIST-MNIST":
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=1e-4)
    else:
        optimizer = torch.optim.SGD(
            model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=1e-4
        )
        main_scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[82, 123], gamma=0.1
        )
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0, total_iters=5
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup_scheduler, main_scheduler], milestones=[5])
        
    loss_func = torch.nn.CrossEntropyLoss()

    model = model.train()
    model = model.to(device)

    for e in range(epoch):
        model = model.train()
        for idx, (img, label) in enumerate(dataloader):
            img = img.to(device)
            label = label.to(device)

            output = model(img)
            loss = loss_func(output, label)
            optimizer.zero_grad()
            loss.backward()
            _ = optimizer.step()

            if idx % 100 == 0:
                logger.info(
                    f"epoch: {e + 1}, batch index: {idx}, loss: {loss.item():.4f}"
                )

        if dataset_name == "cifar-10":
            scheduler.step()

        if (e + 1) % 10 == 0:
            test_acc = _test(model, dataset, device)
            logger.info(f"epoch: {e + 1}, test accuracy: {test_acc['accuracy']:.4f}, lr: {optimizer.param_groups[0]['lr']:.6f}")

    if as_final_model:
        model_file_name = f"{model_name}_{dataset_name}.pth"
    else:
        model_file_name = (
            f"{model_name}_{dataset_name}_{epoch}_{batch_size}_{learning_rate}.pth"
        )

    torch.save(model.cpu().state_dict(), model_file_path / model_file_name)

# @torch.no_grad()
# def _test_train_dataset(model: LeNet | ResNet20, dataset: ut_data.MNIST | ut_data.Cifar10, device: str | torch.device, batch_size: int = 256):
#     dataset.train()
    
#     # dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
#     train_data = dataset.data
#     train_label = dataset.label
    
#     custom_dateset = ut_data.CustomDataset(train_data, train_label, dataset.image_inform, dataset.num_classes, dataset.train_transform, dataset.test_transform, False)
    
#     dataloader = DataLoader(custom_dateset, batch_size=batch_size, shuffle=False)
    
#     model = model.eval()
    
#     preds = []
#     labels = []
#     for img, label in dataloader:
#         img = img.to(device)
#         output = model(img)
        
#         pred = torch.max(output, 1)[1]
#         preds.append(pred.cpu().detach().clone())
#         labels.append(label)
        
#     preds = torch.cat(preds).numpy()
#     labels = torch.cat(labels).numpy()
    
#     result: dict[str, T.Any] = skm.classification_report(labels, preds, output_dict=True, zero_division=0.0)
#     model = model.train()
#     return result["accuracy"]


@torch.no_grad()
def _test(
    model: LeNet | ResNet20,
    dataset: ut_data.MNIST | ut_data.Cifar10 | ut_data.EMNIST_MNIST, 
    device: str | torch.device,
    batch_size: int = 256
):
    dataset.test()

    test_dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    model = model.eval()

    test_output = []
    test_label = []
    
    for img, label in test_dataloader:
        img = img.to(device)
        output = model(img)
        
        test_output.append(output.detach().clone())
        test_label.append(label)

    test_output = torch.cat(test_output).cpu()
    all_preds = torch.max(test_output, dim=1)[1]

    all_preds = all_preds.numpy()
    labels = torch.cat(test_label).numpy()

    result: dict[str, T.Any] = skm.classification_report(
        labels, all_preds, output_dict=True, zero_division=0.0
    )  

    model = model.train()
    dataset.train()
    return result


def train(args):
    if args.all:
        mnist_config = MNIST_eval_default_settings()
        cifar10_config = cifar10_eval_default_settings()

        train_eval_model(mnist_config)
        train_eval_model(cifar10_config)
        return

    if args.default:
        if args.dataset == "MNIST":
            mnist_config = MNIST_eval_default_settings()
            train_eval_model(mnist_config)
        elif args.dataset == "cifar-10":
            cifar10_config = cifar10_eval_default_settings()
            train_eval_model(cifar10_config)
        return

    settings = {}

    settings["dataset"] = args.dataset
    settings["dataset_path"] = args.dataset_path
    settings["model"] = args.model
    settings["model_path"] = args.model_path

    settings["epoch"] = args.epoch
    settings["batch_size"] = args.batch_size
    settings["learning_rate"] = args.learning_rate

    settings["resume"] = args.resume
    settings["as_final_model"] = args.as_final

    train_eval_model(settings)


def main():
    parser = argparse.ArgumentParser(
        prog="eval/prep_eval_model.py", description="Prepare evaluation models"
    )

    _ = parser.add_argument(
        "--all",
        action="store_true",
        default=False,
        help="train all evaluation models. WARNING: If this option is set to True, all other settings will be ignored.",
    )
    _ = parser.add_argument(
        "--default",
        action="store_true",
        default=False,
        help="use default configuration to train evaluation models. WARNING: If this option is set to True, only settings related to the dataset will take effect.",
    )
    _ = parser.add_argument(
        "--as-final",
        action="store_true",
        default=False,
        help="make the trained model as the evaluation model",
    )

    _ = parser.add_argument(
        "--resume", action="store_true", default=False, help="resume to train"
    )
    _ = parser.add_argument(
        "-D",
        "--ds",
        type=str,
        choices=["MNIST", "cifar-10", "EMNIST-MNIST"],
        metavar="str",
        help="dataset name, valid option: MNIST, cifar-10, EMNIST-MNIST",
        dest="dataset",
    )
    _ = parser.add_argument(
        "--ds-path",
        type=str,
        default="./data",
        metavar="str",
        help="dataset path. WARNING: The valid format for the path is ds-path/ds/.",
        dest="dataset_path",
    )

    _ = parser.add_argument(
        "-M",
        "--mdl",
        type=str,
        choices=["LeNet", "ResNet20"],
        metavar="str",
        help="the model used to eval, valid option: LeNet, ResNet20",
        dest="model",
    )
    _ = parser.add_argument(
        "--md-path",
        type=str,
        default="./param",
        metavar="str",
        help="the path to store the model",
        dest="model_path",
    )

    _ = parser.add_argument(
        "-E", "--ep", type=int, metavar="int", help="epoch", dest="epoch"
    )
    _ = parser.add_argument(
        "-B", "--bs", type=int, metavar="int", help="batch size", dest="batch_size"
    )
    _ = parser.add_argument(
        "-L",
        "--lr",
        type=float,
        metavar="float",
        help="learning rate",
        dest="learning_rate",
    )
    
    _ = parser.add_argument(
        "--seed",
        type=int,
        default=20260114,
        metavar="int",
        help="seed",
        dest="seed"
    )

    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()

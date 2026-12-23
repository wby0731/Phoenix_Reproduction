import time
import torch
import pathlib
import argparse

import numpy as np

import utils.data as ut_data
import utils.help_func as ut_help
import utils.resample as ut_resample
import entity.client as ent_cli
import entity.server as ent_ser
import eval.model as eval_mdl
from model.unet import UNetModel
from model.utils import create_gaussian_diffusion


def train(args: argparse.Namespace):
    dataset_name: str = args.dataset_name
    dataset_path: str | pathlib.Path = args.dataset_path

    model_param_path: str | pathlib.Path = args.model_param_path
    model_name: str = args.model_name

    model_mean_type: str = args.model_mean_type
    model_var_type: str = args.model_var_type

    model_channels: int = args.model_channels
    num_channels_multi: list[int] = [int(val) for val in args.num_channels_multi]
    diffusion_steps: int = args.diffusion_steps
    num_res_blocks: int = args.num_res_blocks
    attention_resolutions: list[int] = [int(val) for val in args.attention_resolutions]
    dropout_rate: float = args.dropout_rate
    use_conv_resample: bool = args.use_conv_resample
    num_heads: int = args.num_heads

    diffusion_model_name: str = args.diffusion_model_name
    noise_schedule: str = args.noise_schedule
    sche_sampler: str = args.schedule_sampler

    seed: int = args.seed

    eval_model_name: str = args.eval_model_name
    test_number: int = args.test_number
    use_threshold_filter: bool = args.use_threshold_filter
    threshold_eval_epoch: int = args.threshold_eval_epoch
    batch_size: int = args.batch_size
    learning_rate: float = args.learning_rate
    warmup_epoch: int = args.warmup_epoch
    global_epoch: int = args.global_epoch
    local_epoch: int = args.local_epoch

    server_alpha: float = args.server_alpha
    server_beta: float = args.server_beta

    num_clients: int = args.num_clients
    use_non_iid: bool = args.use_non_iid
    num_pl_layer: int = args.num_pl_layer

    ut_help.set_seed(seed)

    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    if noise_schedule == "lin":
        noise_schedule = "linear"
    elif noise_schedule == "cos":
        noise_schedule = "cosine"

    if sche_sampler == "unf":
        sche_sampler = "uniform"
    elif sche_sampler == "lsm":
        sche_sampler = "loss-second-moment"

    dataset_path = pathlib.Path(dataset_path)
    if dataset_name == "MNIST":
        dataset = ut_data.MNIST(dataset_path)
    elif dataset_name == "cifar-10":
        dataset = ut_data.Cifar10(dataset_path)
    elif dataset_name == "EMNIST-MNIST":
        dataset = ut_data.EMNIST_MNIST(dataset_path)
    elif dataset_name == "EMNIST-Digits":
        dataset = ut_data.EMNIST_Digits(dataset_path)
    elif dataset_name == "EMNIST-Letters":
        dataset = ut_data.EMNIST_Letters(dataset_path)
    else:
        raise ValueError("unknown dataset")

    if eval_model_name == "ResNet20":
        eval_model = eval_mdl.ResNet20(dataset.image_inform, dataset.num_classes)
    elif eval_model_name == "LeNet":
        eval_model = eval_mdl.LeNet(dataset.image_inform, dataset.num_classes)
    else:
        raise ValueError(f"unknown evaluation model: {eval_model_name}")

    if model_var_type == "ln":
        out_channels: int = dataset.image_inform[0] * 2
    else:
        out_channels = dataset.image_inform[0]

    if model_name == "unet":
        C, _, _ = dataset.image_inform
        net = UNetModel(
            C,
            model_channels,
            out_channels,
            num_res_blocks,
            attention_resolutions,
            dropout_rate,
            num_channels_multi,
            num_heads=num_heads,
            conv_resample=use_conv_resample,
        )
    else:
        raise ValueError("unknown model")
    
    # exit(0)
    model_param_size = ut_help.calculate_parameter_size(net)
    model_param_name = f"{ut_help.model_parameter_file_name(model_name, model_param_size, num_clients, dataset_name, global_epoch, local_epoch, batch_size, learning_rate)}.pth"
    print(model_param_name)

    model_param_path = pathlib.Path(model_param_path)
    if (model_param_path / model_param_name).exists():
        print("the diffusion model has been trained")
        return

    if use_threshold_filter:
        if not (model_param_path / f"{eval_model_name}_{dataset_name}.pth").exists():
            raise FileNotFoundError(
                f"{eval_model_name}_{dataset_name}.pth cannot be found"
            )
        eval_model_dict = torch.load(
            model_param_path / f"{eval_model_name}_{dataset_name}.pth"
        )
        _ = eval_model.load_state_dict(eval_model_dict)

    if diffusion_model_name == "DDPM" or diffusion_model_name == "DDIM":
        diffusion_model = create_gaussian_diffusion(
            steps=diffusion_steps,
            learn_sigma=(True if model_var_type == "ln" else False),
            sigma_small=(True if model_var_type == "fs" else False),
            predict_x_start=(True if model_mean_type == "xs" else False),
            noise_schedule=noise_schedule,
        )
    else:
        raise ValueError("unknown diffusion model")

    logger = ut_help.get_logger(
        f"phoenix_train_{ut_help.model_parameter_file_name(model_name, model_param_size, num_clients, dataset_name, global_epoch, local_epoch, batch_size, learning_rate)}"
    )

    logger.info(f"model parameter size: {model_param_size}")
    sampler = ut_resample.create_named_schedule_sampler(sche_sampler, diffusion_model)
    
    server_dataset, clients_dataset = ut_help.split_server_client_dataset(
        dataset, server_beta
    )

    server = ent_ser.Server(
        ut_data.ServerDataset(server_beta, server_alpha, server_dataset),
        sampler,
        num_clients,
        net,
    )

    clients: list[ent_cli.Client] = []
    client_datasets = ut_help.split_client_dataset(
        clients_dataset, num_clients, non_iid=use_non_iid
    )

    pl_layer_start_index, pl_layer_keys = ut_help.find_personalized_layer(
        net, len(num_channels_multi), num_res_blocks, num_pl_layer
    )
    
    for i in range(num_clients):
        client_dataset = ut_data.ClientDataset(client_datasets[i])
        client = ent_cli.Client(
            client_dataset,
            sampler,
            pl_layer_start_index,
            pl_layer_keys,
            eval_model,
            test_number,
            use_threshold_filter,
            device,
        )
        clients.append(client)

    # warmup training
    logger.info("start warmup training")
    net = server.warmup_train(
        net,
        diffusion_model,
        warmup_epoch,
        batch_size,
        learning_rate,
        seed,
        device,
        logger,
    )

    # copy global part to all clients
    for i in range(num_clients):
        clients[i].combine_dataset(server.shared_data_for_client())

    # for client in clients:
    #     labels, label_counts = np.unique(client._dataset.dataset.label, return_counts=True)
    #     print(labels, label_counts)
    
    clients_contribution = []
    for i in range(num_clients):
        clients_contribution.append(clients[i].dataset_length)

    total_clients_contribution = sum(clients_contribution)
    clients_contribution = [
        val / total_clients_contribution for val in clients_contribution
    ]

    # federated training
    for ge in range(global_epoch):
        logger.info(f"start global epoch: {ge}")
        all_local_model_dicts: dict[str, list[torch.Tensor]] = {
            key: [] for key in net.state_dict().keys()
        }
        eval_results: dict[str, list[float]] = {"precision": [], "recall": []}
        if ge >= threshold_eval_epoch and use_threshold_filter:
            threshold_eval = True
        else:
            threshold_eval = False

        start_time = time.time()
        for i in range(num_clients):
            new_local_model_dict, eval_result = clients[i].train(
                net,
                diffusion_model,
                local_epoch,
                batch_size,
                learning_rate,
                seed,
                device,
                eval_model,
                logger,
                i,
                threshold_eval,
            )
            
            for layer_name, param in new_local_model_dict.items():
                if layer_name in pl_layer_keys:
                    continue
                all_local_model_dicts[layer_name].append(
                    param * clients_contribution[i]
                )

            if threshold_eval:
                assert eval_result is not None
                assert (
                    "precision" in eval_result.keys() and "recall" in eval_result.keys()
                )
                eval_results["precision"].append(eval_result["precision"])
                eval_results["recall"].append(eval_result["recall"])

        global_model_current_dict = net.state_dict()
        
        new_global_model_dict: dict[str, torch.Tensor] = {}
        for layer_name, local_model_params in all_local_model_dicts.items():
            if len(local_model_params) == 0:
                new_global_model_dict[layer_name] = global_model_current_dict[layer_name].detach().clone()
            else:
                new_global_model_dict[layer_name] = torch.sum(
                    torch.stack(local_model_params), dim=0
                )

        if threshold_eval:
            raise NotImplementedError("threshold filter is not implemented")

        _ = net.load_state_dict(new_global_model_dict)
        end_time = time.time()
        logger.info(f"training time: {end_time - start_time:.2f}")

    net = net.cpu()
    torch.save(net.state_dict(), model_param_path / model_param_name)
    
    for i in range(num_clients):
        clients[i].save_personalized_layer(i, model_param_path / "pl_param", ut_help.model_parameter_file_name(model_name, model_param_size, num_clients, dataset_name, global_epoch, local_epoch, batch_size, learning_rate))
        

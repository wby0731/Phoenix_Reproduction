import pathlib
import argparse

import torch
import orjson
import numpy as np
import numpy.typing as npt
import torchvision.transforms as trans
import torchvision.utils as tv_utils

import utils.help_func as ut_help
import utils.data as ut_data
import eval.model as eval_mdl
import model.unet as mdl_unet
import model.utils as mdl_utils
import eval.eval_utils as ev_utils
import eval.precision_recall as ev_pre_rec

from PIL import Image

@torch.no_grad()
def eval(args: argparse.Namespace):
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
    timestep_respacing: str = args.timestep_respacing
    rescale_timesteps: bool = args.rescale_timesteps
    
    seed: int = args.seed
    
    # training information
    train_batch_size: int = args.batch_size
    train_lr: float = args.learning_rate
    train_ge: int = args.global_epoch
    train_le: int = args.local_epoch
    num_clients: int = args.num_clients
    
    # evaluation settings
    num_gen_images: int = args.number_of_gen_images
    gen_batch_size: int = args.generate_batch_size
    eval_model_name: str = args.eval_model
    result_path: str | pathlib.Path = args.result_path
    sample_image_path: str | pathlib.Path = args.sample_image_path
    no_regenerate: bool = args.no_regenerate
    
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
    if dataset_name == "EMNIST-MNIST":
        dataset = ut_data.EMNIST_MNIST(dataset_path)
    elif dataset_name == "cifar-10":
        dataset = ut_data.Cifar10(dataset_path)
    else:
        raise NotImplementedError(f"the evaluation on dataset ({dataset_name}) is not implemented")
    
    dataset.train()
    if num_gen_images <= 0:
        num_gen_images = len(dataset)
    
    if gen_batch_size <= 0:
        gen_batch_size = train_batch_size
    
    eval_model_file_name = f"{eval_model_name}_{dataset_name}.pth"
    if eval_model_name == "LeNet":
        eval_model = eval_mdl.LeNet(dataset.image_inform, dataset.num_classes)
    elif eval_model_name == "ResNet20":
        eval_model = eval_mdl.ResNet20(dataset.image_inform, dataset.num_classes)
    else:
        raise NotImplementedError(f"the unknown evaluation model: {eval_model_name}")
    
    if not pathlib.Path(model_param_path, eval_model_file_name).exists():
        raise FileNotFoundError(f"the model file {eval_model_file_name} is not existed")
    
    eval_model_param = torch.load(pathlib.Path(model_param_path, eval_model_file_name))
    _ = eval_model.load_state_dict(eval_model_param)
    
    if model_var_type == "ln":
        out_channels = dataset.image_inform[0] * 2
    else:
        out_channels = dataset.image_inform[0]
        
    if model_name == "unet":
        C, _, _ = dataset.image_inform
        net = mdl_unet.UNetModel(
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
    
    model_param_size = ut_help.calculate_parameter_size(net)
    model_param_name = f"{ut_help.model_parameter_file_name(model_name, model_param_size, num_clients, dataset_name, train_ge, train_le, train_batch_size, train_lr)}.pth"
    
    model_param_path = pathlib.Path(model_param_path)
    print(model_param_path / model_param_name)
    if not (model_param_path / model_param_name).exists():
        raise FileNotFoundError("the unet model file does not exist")
    
    if not (model_param_path / "pl_param").exists():
        raise FileNotFoundError("the personalized layer files do not exist")
    
    personalized_layers = []
    for i in range(num_clients):
        layer_dict = torch.load(model_param_path / "pl_param" / f"{ut_help.model_parameter_file_name(model_name, model_param_size, num_clients, dataset_name, train_ge, train_le, train_batch_size, train_lr)}_client_{i}.pth")
        personalized_layers.append(layer_dict)

    net_param = torch.load(model_param_path / model_param_name)
    
    if diffusion_model_name == "DDPM" or diffusion_model_name == "DDIM":
        diffusion_model = mdl_utils.create_gaussian_diffusion(
            steps=diffusion_steps,
            learn_sigma=(True if model_var_type == "ln" else False),
            sigma_small=(True if model_var_type == "fs" else False),
            predict_x_start=(True if model_mean_type == "xs" else False),
            noise_schedule=noise_schedule,
            timestep_respacing=timestep_respacing,
            rescale_timesteps=rescale_timesteps
        )
    else:
        raise ValueError("unknown diffusion model")
    
    logger = ut_help.get_logger(f"eval_{ut_help.model_parameter_file_name(model_name, model_param_size, num_clients, dataset_name, train_ge, train_le, train_batch_size, train_lr)}")
    
    # num_gen_images = 1
    
    # dataset.test()
    # real_image_numpy = dataset.data[0]
    # real_image = Image.fromarray(real_image_numpy)
    # real_image.save(pathlib.Path(sample_image_path, "real_image.png"))
    
    # real_image_tensor = dataset.train_transform(real_image)
    # assert isinstance(real_image_tensor, torch.Tensor)
    # real_image_tensor = real_image_tensor.unsqueeze(0)
    # noise = torch.randn_like(real_image_tensor)
    # noised_image = diffusion_model.q_sample(real_image_tensor, torch.tensor([999], dtype=torch.long), noise)
    
    # tv_utils.save_image(noised_image, pathlib.Path(sample_image_path, "noised_image.png"), normalize=True, value_range=(-1, 1))
    # print(torch.max(noised_image), torch.min(noised_image))
    
    # for i in range(num_clients):
    #     logger.info(f"test client {i}")
    #     for name, param in personalized_layers[i].items():
    #         net_param[name] = param.detach().clone()

    #     _ = net.load_state_dict(net_param)
    #     image_shape = noised_image.shape
    #     noise = noised_image.detach().clone().to(device)
    #     net = net.eval()
    #     net = net.to(device)
    #     recovered_image = diffusion_model.p_sample_loop(net, image_shape, noise, device=device)
    #     recovered_image = recovered_image.to("cpu")
    #     tv_utils.save_image(recovered_image, pathlib.Path(sample_image_path, f"recovered_image_client_{i}.png"), normalize=True, value_range=(-1, 1))
    
    client_generate_nums: list[int] = []
    for i in range(num_clients):
        if i != num_clients - 1:
            client_generate_num = int(round(num_gen_images / num_clients))
        else:
            client_generate_num = num_gen_images - sum(client_generate_nums)
        client_generate_nums.append(client_generate_num)
    
    n_bootstraps = 5
    sample_image_path = pathlib.Path(sample_image_path)
    for n_test in range(n_bootstraps):
        cur_seed = seed + n_test
        ut_help.set_seed(cur_seed)
        if not no_regenerate:
            generated_images = []
            for i in range(num_clients):
                for name, param in personalized_layers[i].items():
                    net_param[name] = param.detach().clone()
                net = net.cpu()
                _ = net.load_state_dict(net_param)
                net = net.eval()
                net = net.to(device)

                finish_index = 0
                for start_index in range(0, client_generate_nums[i], gen_batch_size):
                    end_index = min(client_generate_nums[i], start_index + gen_batch_size)
                    real_batch_size = end_index - start_index
                    image_shape = (real_batch_size, *dataset.image_inform)
                    noise = torch.randn(image_shape).to(device)
                    
                    if diffusion_model_name == "DDPM":
                        gen_images = diffusion_model.p_sample_loop(net, image_shape, noise, device=device)
                    elif diffusion_model_name == "DDIM":
                        gen_images = diffusion_model.ddim_sample_loop(net, image_shape, noise, device=device)
                    else:
                        raise ValueError(f"unknown diffusion model: {diffusion_model_name}")
                    
                    generated_images.append(gen_images.to("cpu"))
                    finish_index += 1
                    logger.info(f"client {i}, finish index: {finish_index}")
            
            generated_images = torch.cat(generated_images)
            # save images
            generated_images = ((generated_images + 1) * 255 / 2).clamp(0, 255).to(torch.uint8)
            generated_images = generated_images.numpy()
            
            generated_some_image_path = sample_image_path / dataset_name
            if not generated_some_image_path.exists():
                generated_some_image_path.mkdir(parents=True, exist_ok=True)
            
            save_index_perm = np.random.permutation(num_gen_images)[:100]
            assert save_index_perm.shape[0] <= num_gen_images
            assert generated_images.shape[0] == num_gen_images
            
            for i in save_index_perm.tolist():
                img_numpy: npt.NDArray[np.uint8] = generated_images[i]
                if img_numpy.shape[0] == 1:
                    img_numpy = img_numpy.squeeze(0)
                    img = Image.fromarray(img_numpy, mode="L")
                else:
                    img_numpy = img_numpy.transpose(1, 2, 0)
                    img = Image.fromarray(img_numpy, mode="RGB")
                img.save(generated_some_image_path / f"gen_img_{i}_seed_{cur_seed}.png")
                logger.info(f"saved gen_img_{i}_seed_{cur_seed}.png")
            
            if generated_images.shape[1] == 1:
                sample_images = generated_images.squeeze(1)
            else:
                sample_images = generated_images.transpose(0, 2, 3, 1)
            
            np.savez_compressed(sample_image_path / f"{dataset_name}_seed_{cur_seed}.npz", generated_images=sample_images)
        else:
            if (sample_image_path / f"{dataset_name}_seed_{cur_seed}.npz").exists():
                with np.load(sample_image_path / f"{dataset_name}_seed_{cur_seed}.npz") as data:
                    sample_images = data["generated_images"]
                assert isinstance(sample_images, np.ndarray)
                assert sample_images.shape[0] == num_gen_images
            else:
                raise FileNotFoundError(f"{sample_image_path / f'{dataset_name}_seed_{cur_seed}.npz'} is not found")
        
        sample_model_outputs = []
        
        eval_model = eval_model.eval()
        eval_model = eval_model.to(device)
        
        for start_index in range(0, num_gen_images, gen_batch_size):
            end_index = min(num_gen_images, start_index + gen_batch_size)
            
            origin_features = []
            for img in sample_images[start_index: end_index]:
                img = Image.fromarray(img)
                origin_features.append(trans.ToTensor()(img))
            
            origin_features = torch.stack(origin_features)
            origin_features = origin_features.to(device)
            
            output = eval_model(origin_features)
            sample_model_outputs.append(output.cpu().detach().clone())
            
        sample_model_outputs = torch.cat(sample_model_outputs)
        
        inception_score = ev_utils.classifier_score_from_logits(sample_model_outputs)
        
        sample_features = []
        train_data_features = []
        inception_v3_model = eval_mdl.InceptionFeatureExtractor()
        inception_v3_model = inception_v3_model.to(device)
        
        if dataset.image_inform[0] == 1:
            sample_transforms = trans.Compose([
                trans.ToTensor(),
                trans.Lambda(ut_help.repeat_channels),
                trans.Resize((299, 299), antialias=True),
                trans.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            sample_transforms = trans.Compose([
                trans.ToTensor(),
                trans.Resize((299, 299), antialias=True),
                trans.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            
        sample_img_dataset = ev_utils.FIDDataset(sample_images, sample_transforms)
        sample_img_dataloader = torch.utils.data.DataLoader(sample_img_dataset, batch_size=gen_batch_size, num_workers=8)
        
        for data in sample_img_dataloader:
            data = data.to(device)
            features = inception_v3_model(data)
            sample_features.append(features.cpu().detach().clone())
            
        sample_features = torch.cat(sample_features)
        
        dataset.train()
        train_dataset = ev_utils.FIDDataset(dataset.data, sample_transforms)
        train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=gen_batch_size, num_workers=8)
        
        for data in train_dataloader: 
            data = data.to(device)
            features = inception_v3_model(data)
            train_data_features.append(features.cpu().detach().clone())
        
        train_data_features = torch.cat(train_data_features)
        
        fid_score = ev_utils.frechet_classifier_distance_from_activations(train_data_features, sample_features)
        
        if isinstance(eval_model, eval_mdl.LeNet):
            eval_model_feat_ext = eval_mdl.LeNetFeatureExtractor(eval_model)
        elif isinstance(eval_model, eval_mdl.ResNet20):
            eval_model_feat_ext = eval_mdl.ResNet20FeatureExtractor(eval_model)
        else:
            raise NotImplementedError(f"the feature extractor ({type(eval_model)})  is not implemented")
        
        real_data_features = []
        real_dataset = ev_utils.GenerateDataset(dataset.data, dataset.test_transform)
        real_dataloader = torch.utils.data.DataLoader(real_dataset, batch_size=gen_batch_size, num_workers=8)
        
        eval_model_feat_ext = eval_model_feat_ext.to(device)
        eval_model_feat_ext = eval_model_feat_ext.eval()
        
        for data in real_dataloader:
            data = data.to(device)
            features = eval_model_feat_ext(data)
            real_data_features.append(features)
        
        real_data_features = torch.cat(real_data_features)
        
        sample_features = []
        sample_dataset = ev_utils.GenerateDataset(sample_images, transforms=dataset.test_transform)
        sample_dataloader = torch.utils.data.DataLoader(sample_dataset, batch_size=gen_batch_size, num_workers=8)
        
        for data in sample_dataloader:
            data = data.to(device)
            features = eval_model_feat_ext(data)
            sample_features.append(features)
            
        sample_features = torch.cat(sample_features)
        
        precision_and_recall = ev_pre_rec.knn_precision_recall_features(real_data_features, sample_features)
        
        results = {
            "number of images": num_gen_images,
            "inception score": inception_score.item(),
            "FID score": fid_score.item(),
            "precision": precision_and_recall["precision"],
            "recall": precision_and_recall["recall"]
        }
        
        result_path = pathlib.Path(result_path)
        if not result_path.exists():
            result_path.mkdir(parents=True, exist_ok=True)
        
        result_file_name = f"{ut_help.model_parameter_file_name(model_name, model_param_size, num_clients, dataset_name, train_ge, train_le, train_batch_size, train_lr)}_seed_{cur_seed}_eval_results.json"
        
        with open(result_path / result_file_name, "wb") as file:
            _ = file.write(orjson.dumps(results, option=orjson.OPT_INDENT_2 | orjson.OPT_SERIALIZE_NUMPY))
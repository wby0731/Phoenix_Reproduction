# Phoenix Reproduction

This repository is a reproduction version of **Phoenix** ([https://dl.acm.org/doi/abs/10.1145/3589335.3651935](https://dl.acm.org/doi/abs/10.1145/3589335.3651935)) and is not the original author's repository. In this reproduction, we did not implement threshold filtering, because in the discussion of the original paper, this method may lead to a degradation in the performance of the trained model. Therefore, to ensure that Phoenix achieves the best performance, we removed its implementation. This part of the implementation will be added in subsequent versions.

## Installation
Because this repository uses uv for package management throughout, please make sure that uv is installed (uv link: [https://docs.astral.sh/uv/getting-started/installation/](https://docs.astral.sh/uv/getting-started/installation/)).

After installing uv, run the following command to install the full environment.
```shell
uv sync
```

> [!WARNING]
> Here, the pytorch package uses CUDA only on Linux. If you want to install other versions of the pytorch package, please refer to: [https://docs.astral.sh/uv/guides/integration/pytorch/](https://docs.astral.sh/uv/guides/integration/pytorch/)

## Run Experiment

The `run.sh` file contains all training and evaluation code. Before running the training commands in `run.sh`, place the dataset under `data/`. The folder format must be `data/[dataset_name]/...`. All trained parameters will be placed in the `param/` folder.

The `run_prep_eval.sh` file contains the training of the evaluation models LeNet and ResNet20. Before evaluating the trained diffusion model, you need to run this script first to train these two models.
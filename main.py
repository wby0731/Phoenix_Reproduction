import argparse

from scripts.train import train
from scripts.test import eval

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pheonix program")

    # Model Settings
    # model learning type
    _ = parser.add_argument(
        "-MMT",
        "--model-mean-type",
        type=str,
        default="eps",
        choices=["xp", "xs", "eps"],
        metavar="str",
        help="model mean type, the output that the model learned. Options: [xp(x_prev), xs(x_start), ep(epsilon)]",
        dest="model_mean_type",
    )
    _ = parser.add_argument(
        "-MVT",
        "--model-var-type",
        type=str,
        default="fl",
        choices=["ln", "fs", "fl"],
        metavar="str",
        help="model variance type, the variance which is used in denoising process",
        dest="model_var_type",
    )

    # backbone model settings
    _ = parser.add_argument(
        "-MPP",
        "--model-param-path",
        type=str,
        default="./param",
        metavar="str",
        help="the model param path which is used in diffusion model",
        dest="model_param_path",
    )
    _ = parser.add_argument(
        "-M",
        type=str,
        default="unet",
        metavar="str",
        choices=["unet"],
        help="the model which is used in diffusion model",
        dest="model_name",
    )
    _ = parser.add_argument(
        "-MC",
        "--model-channels",
        type=int,
        default=32,
        metavar="int",
        help="the number of base channels which is used in the backbone",
        dest="model_channels",
    )
    _ = parser.add_argument(
        "-NCM",
        "--num-channels-multi",
        default=[1, 2, 2],
        nargs="+",
        metavar="int",
        help="the multiply number which is used to multiply the num_channels to build the resnet block",
        dest="num_channels_multi",
    )
    _ = parser.add_argument(
        "-DFS",
        "--diffusion-steps",
        type=int,
        default=1000,
        metavar="int",
        help="the number of the diffusion steps",
    )
    _ = parser.add_argument(
        "-NRB",
        "--num-res-blocks",
        type=int,
        default=2,
        metavar="int",
        help="the number of the resnet blocks which is used in an encoder or a decoder",
        dest="num_res_blocks",
    )
    _ = parser.add_argument(
        "-AR",
        "--attention-resolutions",
        default=[2, 4],
        nargs="*",
        metavar="int",
        help="the attention resolutions which are used in the medium encoders or decoders",
        dest="attention_resolutions",
    )
    _ = parser.add_argument(
        "-DR",
        "--dropout-rate",
        type=float,
        default=0.0,
        metavar="float",
        help="the dropout rate",
        dest="dropout_rate",
    )
    _ = parser.add_argument(
        "--no-conv-resample",
        action="store_false",
        default=True,
        help="use conv layer to resample or not",
        dest="use_conv_resample",
    )
    _ = parser.add_argument(
        "-NH",
        "--num-heads",
        type=int,
        default=1,
        metavar="int",
        help="number of heads in attention blocks",
        dest="num_heads",
    )

    # diffusion settings
    _ = parser.add_argument(
        "-DM",
        type=str,
        default="DDPM",
        choices=["DDPM", "DDIM"],
        metavar="str",
        help="the diffusion method which is used in this program",
        dest="diffusion_model_name",
    )
    _ = parser.add_argument(
        "-NS",
        type=str,
        default="lin",
        choices=["lin", "cos"],
        metavar="str",
        help="the noise scheduler",
        dest="noise_schedule",
    )
    _ = parser.add_argument(
        "-SS",
        type=str,
        default="unf",
        choices=["unf", "lsm"],
        metavar="str",
        help="the schedule sampler",
        dest="schedule_sampler",
    )
    _ = parser.add_argument(
        "-TSR",
        "--timestep-respacing",
        type=str,
        default="",
        metavar="str",
        dest="timestep_respacing",
        help="timestep respacing setting used for ddim",
    )
    _ = parser.add_argument(
        "-RTS",
        "--rescale-timesteps",
        action="store_true",
        dest="rescale_timesteps",
        help="rescale timesteps or not"   
    )
    
    _ = parser.add_argument(
        "--seed", type=int, default=20260114, metavar="int", help="seed", dest="seed"
    )

    # dataset settings
    _ = parser.add_argument(
        "-D", "--dataset", type=str, default="MNIST", metavar="str", dest="dataset_name"
    )
    _ = parser.add_argument(
        "--dataset-path", type=str, default="./data", metavar="str", dest="dataset_path"
    )

    sub_parsers = parser.add_subparsers(metavar="ACTION")

    # Training Settings
    parser_train = sub_parsers.add_parser(name="train", help="train diffusion model")
    _ = parser_train.add_argument(
        "-BS",
        "--batch-size",
        type=int,
        default=128,
        metavar="int",
        help="batch size",
        dest="batch_size",
    )
    _ = parser_train.add_argument(
        "-LR",
        "--learning-rate",
        type=float,
        default=0.0001,
        metavar="float",
        help="learning rate",
        dest="learning_rate",
    )

    _ = parser_train.add_argument(
        "-GE",
        "--global-epoch",
        type=int,
        default=10,
        metavar="int",
        help="Global epoch",
        dest="global_epoch",
    )

    _ = parser_train.add_argument(
        "-LE",
        "--local-epoch",
        type=int,
        default=20,
        metavar="int",
        help="local epoch",
        dest="local_epoch",
    )
    _ = parser_train.add_argument(
        "-WE",
        "--warmup-epoch",
        type=int,
        default=50,
        metavar="int",
        help="warmup epoch",
        dest="warmup_epoch",
    )

    # Client Settings
    _ = parser_train.add_argument(
        "-N",
        "--num-clients",
        type=int,
        default=10,
        metavar="int",
        help="the number of clients",
        dest="num_clients",
    )
    _ = parser_train.add_argument(
        "--use-non-iid",
        action="store_true",
        help="the client's dataset is non-iid or not",
    )
    _ = parser_train.add_argument(
        "--num-pl-layer",
        type=int,
        default=1,
        metavar="int",
        help="the number of ResBlock for personalized layers",
        dest="num_pl_layer",
    )
    _ = parser_train.add_argument(
        "--use-thres-filter",
        action="store_true",
        help="use threshold filter or not",
        dest="use_threshold_filter",
    )
    _ = parser_train.add_argument(
        "--thres-eval-epoch",
        type=int,
        default=5,
        metavar="int",
        help="threshold filter starting epoch",
        dest="threshold_eval_epoch",
    )

    # Server Settings
    _ = parser_train.add_argument(
        "--server-alpha",
        type=float,
        default=1.0,
        metavar="float",
        help="the percentage of server dataset used for client training, max value: 1.0",
        dest="server_alpha",
    )
    _ = parser_train.add_argument(
        "--server-beta",
        type=float,
        default=0.25,
        metavar="float",
        help="the percentage of the original dataset held by the server",
        dest="server_beta",
    )

    # Evaluation model configuration
    _ = parser_train.add_argument(
        "-EM",
        "--eval-model",
        type=str,
        default="LeNet",
        metavar="str",
        help="the evaluation model used for each client",
        dest="eval_model_name",
    )
    _ = parser_train.add_argument(
        "--test-number",
        type=int,
        default=1000,
        metavar="int",
        help="the number of images which is generated by each client",
        dest="test_number",
    )

    parser_train.set_defaults(func=train)

    parser_eval = sub_parsers.add_parser("eval")

    # training information
    _ = parser_eval.add_argument(
        "-BS",
        "--batch-size",
        type=int,
        default=128,
        metavar="int",
        help="batch size",
        dest="batch_size",
    )
    _ = parser_eval.add_argument(
        "-LR",
        "--learning-rate",
        type=float,
        default=0.0001,
        metavar="float",
        help="learning rate",
        dest="learning_rate",
    )
    _ = parser_eval.add_argument(
        "-GE",
        "--global-epoch",
        type=int,
        default=10,
        metavar="int",
        help="Global epoch",
        dest="global_epoch",
    )
    _ = parser_eval.add_argument(
        "-LE",
        "--local-epoch",
        type=int,
        default=20,
        metavar="int",
        help="local epoch",
        dest="local_epoch",
    )
    _ = parser_eval.add_argument(
        "-N",
        "--num-clients",
        type=int,
        default=10,
        metavar="int",
        help="the number of clients",
        dest="num_clients",
    )

    # evaluation settings
    _ = parser_eval.add_argument(
        "--num-gen-images",
        type=int,
        default=50000,
        metavar="int",
        help="number of generated images",
        dest="number_of_gen_images",
    )

    _ = parser_eval.add_argument(
        "--gen-batch-size",
        type=int,
        default=-1,
        metavar="int",
        help="generating batch size",
        dest="generate_batch_size",
    )

    _ = parser_eval.add_argument(
        "--eval-model",
        type=str,
        required=True,
        metavar="str",
        help="the feature extraction model",
        dest="eval_model",
    )

    _ = parser_eval.add_argument(
        "--result-path",
        type=str,
        default="./exp_results",
        metavar="str",
        help="the evaluation result path",
        dest="result_path",
    )

    _ = parser_eval.add_argument(
        "--sample-img-path",
        type=str,
        default="./sample_images",
        metavar="str",
        help="the path to all generated images",
        dest="sample_image_path",
    )

    _ = parser_eval.add_argument(
        "--no-regen",
        action="store_true",
        help="use existed images or not",
        dest="no_regenerate",
    )

    parser_eval.set_defaults(func=eval)
    args = parser.parse_args()
    args.func(args)

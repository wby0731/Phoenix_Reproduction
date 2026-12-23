# python -m eval.prep_eval_model --default -D MNIST
# python -m eval.prep_eval_model --default -D cifar-10 

uv run -m eval.prep_eval_model --as-final -D EMNIST-MNIST -M LeNet -E 100 -B 64 --lr 0.001
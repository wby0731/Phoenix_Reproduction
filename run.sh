#################################################
# EMNIST-MNIST Experiment
#################################################
# uv run -m main -NS cos -NCM 1 2 2 -AR 2 4 -MC 64 -D EMNIST-MNIST train -WE 50 -LE 20 -GE 10 -N 5 -LR 0.0001
# uv run -m main -NS cos -NCM 1 2 2 -AR 2 4 -MC 64 -D EMNIST-MNIST -TSR ddim100 -RTS -DM DDIM eval --num-gen-images -1 --gen-batch-size 256 --eval-model LeNet -LE 20 -GE 10 -N 5 -LR 0.0001

#################################################
# Cifar-10 Experiment
#################################################
# uv run -m main -NS cos -NCM 1 2 2 2 -MC 128 -AR 2 4 -D cifar-10 train -WE 50 -LE 20 -GE 10 -N 5 -LR 0.0001 -BS 128
# uv run -m main -NS cos -NCM 1 2 2 2 -MC 128 -AR 2 4 -D cifar-10 -TSR ddim100 -RTS -DM DDIM eval --num-gen-images -1 --gen-batch-size 256 --eval-model ResNet20 -LE 20 -GE 10 -N 5 -LR 0.0001

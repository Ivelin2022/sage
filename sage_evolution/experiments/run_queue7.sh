#!/bin/bash
# Second-generation operators (exp10) across datasets and capacities.
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 experiments/exp10_operators_v2.py --dataset mnist --cap 100 --seeds 5 --workers 2 > logs/exp10_mnist_cap100_stdout.txt 2>&1
python3 experiments/exp10_operators_v2.py --dataset cifar10 --cap 100 --seeds 5 --workers 2 > logs/exp10_cifar10_cap100_stdout.txt 2>&1
python3 experiments/exp10_operators_v2.py --dataset fashion --cap 100 --seeds 5 --workers 2 > logs/exp10_fashion_cap100_stdout.txt 2>&1
python3 experiments/exp10_operators_v2.py --dataset mnist --cap 500 --seeds 3 --workers 2 > logs/exp10_mnist_cap500_stdout.txt 2>&1
python3 experiments/exp10_operators_v2.py --dataset cifar10_rc --cap 100 --seeds 3 --workers 2 > logs/exp10_cifar10_rc_cap100_stdout.txt 2>&1
python3 experiments/exp10_operators_v2.py --dataset mnist --cap 20 --seeds 5 --workers 2 > logs/exp10_mnist_cap20_stdout.txt 2>&1
python3 experiments/exp10_operators_v2.py --dataset cifar100 --cap 500 --seeds 2 --workers 2 > logs/exp10_cifar100_cap500_stdout.txt 2>&1
date > logs/queue7_done.txt

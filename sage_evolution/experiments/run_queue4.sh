#!/bin/bash
# CIFAR runs (raw-pixel PCA-64 features), launched after the network allowed the CIFAR host.
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs
python3 experiments/exp06_confirm.py --seeds 10 --cap 100 --dataset cifar10 --workers 4 > logs/exp06_cifar10_cap100_stdout.txt 2>&1
python3 experiments/exp03_mnist_main.py --seeds 10 --caps 100,500 --dataset cifar10 --workers 4 > logs/exp03_cifar10_stdout.txt 2>&1
SE_DATASET=cifar10 python3 experiments/exp04_mnist_incremental.py --seeds 10 --workers 4 > logs/exp04_cifar10_stdout.txt 2>&1
python3 experiments/exp06_confirm.py --seeds 10 --cap 500 --dataset cifar100 --workers 4 > logs/exp06_cifar100_cap500_stdout.txt 2>&1
date > logs/queue4_done.txt

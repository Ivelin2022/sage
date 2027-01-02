#!/bin/bash
# CIFAR runs on frozen random-convolution features (Coates-style, label-free); starts after queue 4.
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
while [ ! -f logs/queue4_done.txt ]; do sleep 60; done
python3 experiments/exp06_confirm.py --seeds 10 --cap 100 --dataset cifar10_rc --workers 4 > logs/exp06_cifar10_rc_cap100_stdout.txt 2>&1
python3 experiments/exp06_confirm.py --seeds 10 --cap 500 --dataset cifar100_rc --workers 4 > logs/exp06_cifar100_rc_cap500_stdout.txt 2>&1
python3 experiments/exp03_mnist_main.py --seeds 10 --caps 100,500 --dataset cifar10_rc --workers 4 > logs/exp03_cifar10_rc_stdout.txt 2>&1
SE_DATASET=cifar10_rc python3 experiments/exp04_mnist_incremental.py --seeds 10 --workers 4 > logs/exp04_cifar10_rc_stdout.txt 2>&1
date > logs/queue5_done.txt

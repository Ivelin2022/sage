#!/bin/bash
# CIFAR queue, relaunched after a session restart killed queues 4-6 mid-run. Low priority:
# the methodology experiments (exp09-11, exp04-anchor, exp10) come first.
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 experiments/exp08_cifar_budget.py --seeds 2 --workers 2 > logs/exp08_cifar_budget_stdout.txt 2>&1
python3 experiments/exp06_confirm.py --seeds 6 --cap 500 --dataset cifar100 --workers 2 > logs/exp06_cifar100_cap500_stdout.txt 2>&1
python3 experiments/exp06_confirm.py --seeds 6 --cap 100 --dataset cifar10_rc --workers 2 > logs/exp06_cifar10_rc_cap100_stdout.txt 2>&1
python3 experiments/exp06_confirm.py --seeds 4 --cap 500 --dataset cifar100_rc --workers 2 > logs/exp06_cifar100_rc_cap500_stdout.txt 2>&1
SE_DATASET=cifar10 python3 experiments/exp04_mnist_incremental.py --seeds 10 --workers 2 > logs/exp04_cifar10_stdout.txt 2>&1
SE_DATASET=cifar10_rc python3 experiments/exp04_mnist_incremental.py --seeds 10 --workers 2 > logs/exp04_cifar10_rc_stdout.txt 2>&1
python3 experiments/exp03_mnist_main.py --seeds 10 --caps 100,500 --dataset cifar10_rc --workers 2 > logs/exp03_cifar10_rc_stdout.txt 2>&1
date > logs/queue8_done.txt

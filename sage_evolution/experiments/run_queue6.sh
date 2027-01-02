#!/bin/bash
# Re-run of the class-incremental CIFAR-10 protocols with 2 workers (4 workers + the budget study
# exceeded the container's memory limit and the kernel killed a worker). Starts after queue 5.
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
while [ ! -f logs/queue5_done.txt ]; do sleep 60; done
SE_DATASET=cifar10 python3 experiments/exp04_mnist_incremental.py --seeds 10 --workers 2 > logs/exp04_cifar10_stdout.txt 2>&1
if [ ! -f results/exp04_cifar10_rc_incremental_summary.json ]; then
  SE_DATASET=cifar10_rc python3 experiments/exp04_mnist_incremental.py --seeds 10 --workers 2 > logs/exp04_cifar10_rc_stdout.txt 2>&1
fi
date > logs/queue6_done.txt

#!/bin/sh
# Second queue: class-incremental variants with selection on the task's write slice
# (MNIST and Fashion-MNIST), run after the first queue finishes.
cd "$(dirname "$0")/.."
while [ ! -f logs/queue_done.txt ]; do sleep 30; done
SE_SEL=train python3 experiments/exp04_mnist_incremental.py --seeds 10 --attempts 500 --workers 3 --tag _seltrain > logs/exp04_seltrain_stdout.txt 2>&1
echo QUEUE2 DONE > logs/queue2_done.txt

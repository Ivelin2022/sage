#!/bin/sh
# Sequential queue: waits for the main MNIST run (exp03) to finish, then runs the
# remaining experiments with 3 workers each. Logs in logs/.
cd "$(dirname "$0")/.."
while pgrep -f "exp03_mnist_main.py --seeds 10 --caps 100,200,500" > /dev/null; do sleep 30; done
python3 experiments/exp03_mnist_main.py --seeds 10 --caps 20,50 --attempts 2000 --workers 3 --tag _lowcap > logs/exp03_lowcap_stdout.txt 2>&1
python3 experiments/exp03_mnist_main.py --seeds 30 --caps 100 --attempts 2000 --workers 3 --tag _n30 > logs/exp03_n30_stdout.txt 2>&1
python3 experiments/exp03_mnist_main.py --seeds 10 --caps 100,500 --attempts 2000 --workers 3 --dataset fashion > logs/exp03_fashion_stdout.txt 2>&1
SE_DATASET=fashion python3 experiments/exp04_mnist_incremental.py --seeds 10 --attempts 500 --workers 3 > logs/exp04_fashion_stdout.txt 2>&1
python3 experiments/exp07_robustness.py --seeds 10 --attempts 2000 --workers 3 > logs/exp07_stdout.txt 2>&1
echo QUEUE DONE > logs/queue_done.txt

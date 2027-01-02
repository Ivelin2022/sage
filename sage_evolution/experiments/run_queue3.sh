#!/bin/sh
cd "$(dirname "$0")/.."
python3 experiments/exp06_confirm.py --seeds 30 --cap 100 --workers 4 > logs/exp06_cap100_stdout.txt 2>&1
python3 experiments/exp06_confirm.py --seeds 10 --cap 100 --dataset fashion --workers 4 > logs/exp06_fashion_stdout.txt 2>&1
python3 experiments/exp06_confirm.py --seeds 10 --cap 20 --workers 4 > logs/exp06_cap20_stdout.txt 2>&1
python3 experiments/exp06_confirm.py --seeds 10 --cap 500 --workers 4 > logs/exp06_cap500_stdout.txt 2>&1
echo QUEUE3 DONE > logs/queue3_done.txt

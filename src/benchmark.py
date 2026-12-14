import os
from statistics import mean
from time import perf_counter

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch

from ade import ade_forecasts
from nn import neural
from trees import trees


RUNS = 10


def main() -> None:
    torch.set_num_threads(1)
    methods = (('ADE', ade_forecasts), ('NN', neural), ('Trees', trees))
    runtimes = {name: [] for name, _ in methods}

    for _ in range(RUNS):
        for name, method in methods:
            start = perf_counter()
            method(report=False)
            runtimes[name].append(perf_counter() - start)

    print(f'Average runtime over {RUNS} runs (seconds)')
    for name, timings in runtimes.items():
        print(f'{name:<6} {mean(timings):>9.3f}')


if __name__ == '__main__':
    main()

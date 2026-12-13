import os
from time import perf_counter

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import matplotlib.pyplot as plt

from ade import ade
from nn import main as nn_main
from trees import main as trees_main


def main():
    runtimes = {}
    for name, method in (('ADE', ade), ('NN', nn_main), ('Trees', trees_main)):
        start = perf_counter()
        method(show=False)
        runtimes[name] = perf_counter() - start

    print('\nRuntime by method (seconds)')
    for name, elapsed in runtimes.items():
        print(f'{name:<6} {elapsed:>9.3f}')

    plt.show()


if __name__ == "__main__": 
    main()

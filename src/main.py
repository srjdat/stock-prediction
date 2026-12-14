import os
from time import perf_counter

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import matplotlib.pyplot as plt

from ade import ade
from nn import main as nn_main
from trees import main as trees_main


def main():
    # no timer on here just run all three and show the plot after
    for method in (ade, nn_main, trees_main): 
        method(show=False)
    plt.show()


if __name__ == "__main__": 
    main()

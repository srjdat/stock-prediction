import os

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import matplotlib.pyplot as plt

from ade import ade
from nn import main as nn_main
from trees import main as trees_main


def main():
    ade(show=False)
    nn_main(show=False)
    trees_main(show=False)
    plt.show()


if __name__ == "__main__": 
    main()

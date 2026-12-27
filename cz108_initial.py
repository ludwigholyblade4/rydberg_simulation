"""Also evaluate the project's first finite-edge calibration, separately from Eq. 1."""
import cz108_average as avg
from cz108_noise import modes_table
from cz108 import build,ProcessPoolExecutor

if __name__=='__main__':
    build(['initial20'],['total'])
    avg.NAMES=['initial20']
    avg.doppler()
    with ProcessPoolExecutor(8) as pool:
        modes_table(pool,'initial20')

"""Use native PairInteraction eigenvectors at zeroes from the polynomial solver."""
from pi53 import *

def checkpoints(tag):
    roots=read(OUT/(tag+'_roots.csv'))
    def nearest(pos):return min(roots,key=lambda q:abs(float(q['R_um'])-pos))
    def brightest(a,b):
        return max([q for q in roots if a<=float(q['R_um'])<=b],key=lambda q:float(q['weight']))
    extra=[]
    if tag=='Q25':
        pts=[brightest(1.80,2.),brightest(2.,2.18),brightest(2.36,2.54),brightest(2.54,2.76)]
        extra=[3.4,3.7]
    elif tag=='D25':
        pts=[nearest(2.5),brightest(1.80,2.),brightest(2.54,2.76)]
        extra=[3.4,3.7]
    elif tag in ('Q60','D60','Q6'):
        pts=[brightest(1.70,2.85)]
    else:pts=[max(roots,key=lambda q:float(q['weight']))]
    return extra+[float(pt['R_um']) for pt in pts]
if __name__=='__main__':
    for tag in sys.argv[1:] or JOBS:run((tag,checkpoints(tag)))

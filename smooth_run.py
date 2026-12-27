"""Run all stages, or pass a subset of: scan noise profiles report plot."""
from cz53_smooth import run_scan
from smooth_results import ancillary,report
import sys

if __name__=='__main__':
    args=sys.argv[1:] or ['scan','noise','profiles','report','plot']
    if 'scan' in args: run_scan()
    if 'noise' in args: ancillary()
    if 'profiles' in args:
        from smooth_results import profiles
        profiles()
    if 'report' in args: report()
    if 'plot' in args:
        from smooth_plot import plot
        plot()

"""Reproduce the literature comparison from digitized spectra. Frequencies in Hz."""
from pathlib import Path
import sys
import numpy as np

BASE = Path(__file__).resolve().parent
OUT = BASE / "history"
SPEC = OUT / "fig7_spectrum.csv"


def digitize(pdf):
    """Optional, for the 9-page arXiv:1802.10424 PDF. Requires PyMuPDF."""
    import pymupdf
    with pymupdf.open(pdf) as doc:
        pix = doc[4].get_pixmap(matrix=pymupdf.Matrix(5, 5),
                                clip=pymupdf.Rect(56, 50, 290, 183))
        rgb = np.frombuffer(pix.samples, np.uint8).reshape(665, 1170, 3)
    x = np.arange(240, 1112)
    lines = np.full((3, x.size), np.nan)
    for i, col in enumerate(x):
        r, g, b = rgb[86:524, col].T
        red = np.flatnonzero((r > 150) & (g < 100) & (b < 100))
        blue = np.flatnonzero((b > 135) & (r < 110) & (g < 110))
        if red.size:
            lines[0, i] = np.median(red)
        if blue.size:
            lines[1, i] = np.median(blue[blue >= blue[-1]-8])
            if blue[-1] - blue[0] > 30:
                lines[2, i] = np.median(blue[blue <= blue[0]+8])
    for y in lines:
        good = np.isfinite(y)
        y[:] = np.interp(x, x[good], y[good])
    f = 1e6 * 10**((x-867)/414)
    s = 10**((525-86-lines)/110)
    np.savetxt(SPEC, np.column_stack((f, s.T)), delimiter=',', fmt='%.9g',
               header='Hz,Snu795,Snu950,Snu950_high_gain', comments='')


def power(f, width=500e3):
    return 1/(1+(2*f/width)**2)


def kernel(f, drive, n):
    """Leading inversion/return loss for n half-periods, one-sided frequency PSD."""
    t = n/(2*drive)
    def box(u):
        return t*np.sinc(u*t)*np.exp(1j*np.pi*u*t)
    return (np.pi/2)**2 * abs(box(f+drive)-box(f-drive))**2


def run():
    f, red, ir, high = np.loadtxt(SPEC, delimiter=',', skiprows=1).T
    s = red+4*ir
    noisy = red+4*high
    spectra = np.array([s, noisy, s*power(f)])
    drives = np.linspace(.25, 3, 276)*1e6
    loss = np.array([np.trapezoid(spectra*(kernel(f, d, 4)+kernel(f, d, 5)), f)
                     for d in drives])
    np.savetxt(OUT/'rabi.csv', np.column_stack((drives, loss)), delimiter=',',
               header='drive_Hz,loss5_normal,loss5_increased_gain,loss5_ideal_filter', comments='')
    for i in range(3):
        print('peak MHz and loss', drives[loss[:, i].argmax()]/1e6, loss[:, i].max())
    print('Snu at 1 MHz', [np.interp(1e6, f, a) for a in [red,ir,high,s,noisy]])
    for d in [0.65e6, 1e6, 1.3e6, 2e6]:
        print(d, 'pi loss', np.trapezoid(spectra*kernel(f,d,1), f),
              'fifth contrast loss', loss[np.argmin(abs(drives-d))])
    g,a,b,k,_ = np.loadtxt(BASE/'phase_results/weighted_response.csv', delimiter=',',skiprows=1).T
    w = np.array([a,b])*k*1e6
    before = np.trapezoid(w,g)
    after = np.trapezoid(w*power(g),g)
    print('420 ppm',before,after,before-after)
    np.savetxt(OUT/'cz.csv',np.column_stack(([1,2],before,after,before-after)),
               delimiter=',', header='trace,original_ppm,filtered_ppm,gain_ppm', comments='')
    return f, s, noisy, drives, loss, g, w


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    if len(sys.argv)>1:
        digitize(sys.argv[1])
    data = run()

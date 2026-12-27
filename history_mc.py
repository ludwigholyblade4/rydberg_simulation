"""Independent resonant two-level propagation with band-limited Gaussian detuning."""
from history_phase import SPEC, OUT, power, np


def propagate(detuning, drive, dt, half):
    # H/h = (drive X + detuning Z)/2, all frequencies in Hz
    a = np.ones(len(detuning),complex)
    b = np.zeros_like(a)
    for i,d in enumerate(detuning.T,1):
        q = np.hypot(d,drive)
        c = np.cos(np.pi*q*dt)
        z = -1j*np.sin(np.pi*q*dt)/q
        a,b = (c+d*z)*a+(drive*z)*b,(drive*z)*a+(c-d*z)*b
        if i==4*half:
            p4 = abs(b)**2
    return abs(b)**2-p4


def samples(drive, half=100, blocks=32, seed=2018):
    # exact 5 half-cycles. FFT length chosen to resolve the measured spectrum
    rng = np.random.default_rng(seed)
    dt = .5/(drive*half)
    n = 2**int(np.ceil(np.log2(1/(dt*16000))))
    freq = np.fft.rfftfreq(n,dt)
    f,red,ir,high = np.loadtxt(SPEC, delimiter=',',skiprows=1).T
    normal = red+4*ir
    specs = [normal, 2*normal, red+4*high, normal*power(f)]
    band = (freq>=f[0]) & (freq<=f[-1])
    sig = np.sqrt(np.array([np.interp(freq[band],f,s) for s in specs])*freq[1])/2
    for _ in range(blocks):
        x = np.zeros((128,len(freq)),complex)
        z = rng.normal(size=(2,128,band.sum()))
        batch = []
        for scale in sig:
            x[:,band] = (z[0]+1j*z[1])*scale
            d = np.fft.irfft(x,norm='forward')[:,:5*half]
            batch.append(propagate(d,drive,dt,half))
        yield np.array(batch)


if __name__=='__main__':
    rows = []
    for d in [.8e6,1e6,1.3e6,2e6]:
        c = np.hstack(list(samples(d)))
        for label, v in zip(['normal','two_sided_convention','high_gain','ideal_filter'],c):
            rows.append((d,label, v.size, v.mean(),v.std(ddof=1)/np.sqrt(v.size)))
            print(d,label,'%.5f +/- %.5f'%rows[-1][-2:])
    np.savetxt(OUT/'monte_carlo.csv', rows, fmt='%s', delimiter=',',
               header='drive_Hz,case,shots,P5_minus_P4,MC_sem',comments='')

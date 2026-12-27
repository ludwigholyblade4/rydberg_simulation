import pairinteraction as pi
print(pi.__version__, flush=True)
k=pi.KetAtom("Rb", n=53,l=0,j=.5,m=.5)
print(k,pi.C6(k,k).get(unit='planck_constant * MHz * micrometer^6'))
import arc
a=arc.Rubidium87()
print(a.getTransitionWavelength(6,1,1.5,53,0,.5))

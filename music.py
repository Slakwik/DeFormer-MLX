import sys
sys.path.insert(0,'packages')
import numpy as np,soundfile as sf
sr=44100
t=np.arange(4*sr)/sr
x=np.zeros((len(t),2))
rng=np.random.default_rng(42)
for i,f in enumerate([110,87.307,130.81,98]):
    s=slice(i*sr,(i+1)*sr)
    u=t[s]-i
    b=u%.5
    noise=rng.normal(size=len(u))
    base=.18*np.sin(2*np.pi*f*u)*np.exp(-2*b)+.25*np.sin(2*np.pi*(49*b+2*(1-np.exp(-50*b))))*np.exp(-19*b)
    hats=.045*noise*np.exp(-60*(u%.25))
    snare=.095*noise*np.exp(-20*((u+.5)%1))
    for c in range(2):
        chord=sum(.08*np.sin(4*np.pi*f*2**(j/12)*u+c*j*.08)*np.exp(-3*u) for j in [0,3 if i==0 else 4,7,12])
        x[s,c]=(base+hats+snare+chord)*np.minimum(1,200*u)*np.minimum(1,200*(1-u))
sf.write('music.wav',x,sr,subtype='FLOAT')

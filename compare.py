import sys
sys.path.insert(0,'packages')
import numpy as np,soundfile as sf
from pathlib import Path
src=Path('run-balanced')
assert len(list(src.glob('*.wav')))==12
for mode in ('balanced','max','eco'):
 d=Path('run-'+mode)
 assert len(list(d.glob('*.wav')))==12
 err=energy=0
 for file in sorted(src.glob('*.wav')):
    a,sr=sf.read(d/file.name)
    b=sf.read(file)[0]
    assert sr==44100 and a.shape==(176400,2) and np.isfinite(a).all() and np.any(a)
    err+=np.sum((a-b)**2)
    energy+=np.sum(b**2)
    if mode=='balanced': print(file.name, 'rms', round(float(np.std(a)),5))
 print(mode,'relative difference to balanced', (err/energy)**.5)

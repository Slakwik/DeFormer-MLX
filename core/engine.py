import sys,subprocess,shutil,contextlib,time,os
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path[:0]=[str(root),str(root.parent/'packages')]
from network import Network,mx,np
import soundfile as sf

def run():
    source,folder,model,mode,overlap,names=sys.argv[1:]
    names=names.split(',')
    folder=Path(folder)
    audio=folder/'.input.wav'
    flag=folder/'.pause'
    paused=0
    def poll():
        nonlocal paused
        if flag.exists():
            t=time.monotonic()
            mx.clear_cache()
            while flag.exists(): time.sleep(.15)
            paused+=time.monotonic()-t
    if mode=='eco': os.nice(10)
    print('Подготовка аудио')
    try:
        subprocess.run(['/usr/bin/afconvert','-f','WAVE','-d','LEF32@44100','-c','2',source,str(audio)],check=True)
    except subprocess.CalledProcessError:
        raise ValueError('Не удалось прочитать аудио. Попробуйте WAV или AIFF.')
    print('Загрузка DeFormer-'+model.upper()+' · MLX')
    net=Network(model,mode,poll)
    seg=176400
    indices=[net.cfg['sources'].index(n) for n in names]
    with contextlib.ExitStack() as stack:
        inp=stack.enter_context(sf.SoundFile(audio))
        n=len(inp)
        if not n: raise ValueError('Пустой аудиофайл')
        if shutil.disk_usage(folder).free<n*8*len(names)+100000000:
            raise ValueError('Недостаточно места для экспорта')
        outputs=[stack.enter_context(sf.SoundFile(folder/(name+'.wav'),'w',44100,2,subtype='FLOAT')) for name in names]
        end=max(n-seg,0)
        starts=list(range(0,end+1,seg*(100-int(overlap))//100))
        if starts[-1]<end: starts.append(end)
        w=np.maximum(np.hanning(seg+1)[:-1],.01).astype('float32')
        acc=np.zeros((len(names),2,seg),np.float32)
        norm=np.zeros(seg,np.float32)
        start=time.monotonic()
        for i,s in enumerate(starts):
            def report(progress):
                done=i+progress
                eta=(time.monotonic()-start-paused)*(len(starts)-done)/done if done>=1 else -1
                print(f'@{done:.4f}/{len(starts)}/{int(eta)}/{mx.get_peak_memory()/1e9:.2f}')
            report(0)
            inp.seek(s)
            x=inp.read(seg,dtype='float32',fill_value=0).T.copy()
            y=net.predict(x,indices,report)
            if not np.isfinite(y).all(): raise ValueError('Ошибка вычислений MLX. Проверьте уровень входного сигнала.')
            acc+=y*w
            norm+=w
            count=(starts[i+1] if i+1<len(starts) else n)-s
            for f,z in zip(outputs,acc[...,:count]/norm[:count]):
                f.write(z.T.copy())
            acc=np.roll(acc,-count,-1)
            norm=np.roll(norm,-count)
            acc[...,-count:]=0
            norm[-count:]=0
    audio.unlink()
    flag.unlink(missing_ok=True)
    report(1)
if __name__=='__main__': run()

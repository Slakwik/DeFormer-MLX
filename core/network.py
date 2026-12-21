# DeFormer (Meta Platforms, Inc. and affiliates), MLX inference adaptation.
# See LICENSE and NOTICE.txt. For released S and M checkpoints only.
import time, math, json, os
from pathlib import Path
import numpy as np
import mlx.core as mx

root=Path(__file__).resolve().parent
def gelu(x):
    return 0.5*x*(1+mx.erf(x*0.7071067811865476))

class Network:
    def __init__(self,name,mode,poll=lambda:None):
        self.cfg=json.loads((root/(name+'.json')).read_text())
        self.batch,self.cool,self.cache={'eco':(2,.65,96),'balanced':(6,.12,256),'max':(12,0,512)}[mode]
        self.poll=poll
        mx.set_cache_limit(self.cache*1024**2)
        self.dtype=mx.float16
        self.w={}
        for key,v in mx.load(str(root.parent/f'deformer_{name}.safetensors')).items():
            self.w[key]=v.astype(self.dtype)
            mx.eval(self.w[key])
        self.trig={}
        self.last=time.monotonic()

    def ready(self,x):
        mx.eval(x)
        now=time.monotonic()
        if self.cool: time.sleep(min(.45,self.cool*(now-self.last)))
        self.poll()
        self.last=time.monotonic()
        return x

    def chunks(self,x,size,fn):
        return self.ready(mx.concatenate([self.ready(fn(x[i:i+size])) for i in range(0,len(x),size)]))

    def linear(self,x,p):
        return mx.addmm(self.w[p+'.bias'],x,self.w[p+'.weight'].T)

    def norm(self,x,p):
        return mx.fast.layer_norm(x,self.w[p+'.weight'],self.w[p+'.bias'],1e-5)

    def mlp(self,x,p):
        z=self.norm(x,p+'.norm')
        return x+self.linear(gelu(self.linear(z,p+'.mlp.0')),p+'.mlp.2')

    def attention(self,x,p,tokens):
        b,l,c=x.shape
        qkv=self.linear(self.norm(x,p+'.norm'),p+'.attn.qkv')
        q,k,v=qkv.reshape(b,l,3,c//64,64).transpose(2,0,3,1,4)
        if (l,tokens) not in self.trig:
            ids=np.arange(l,dtype=np.float32)
            inv=1/(10000**(np.arange(0,32,2,dtype=np.float32)/32))
            a=(np.stack([ids,ids%tokens],axis=1)[:,:,None]*inv).reshape(l,32)
            self.trig[l,tokens]=[mx.array(fn(a),dtype=self.dtype) for fn in (np.cos,np.sin)]
        co,si=self.trig[l,tokens]
        def rotate(y,key):
            y=mx.fast.rms_norm(y,self.w[p+'.attn.'+key+'_norm.scale'],1e-6)
            a,b=y[...,::2],y[...,1::2]
            return mx.stack([a*co-b*si,a*si+b*co],axis=-1).reshape(y.shape)
        z=mx.fast.scaled_dot_product_attention(rotate(q,'q'),rotate(k,'k'),v,scale=0.125)
        return x+self.linear(z.transpose(0,2,1,3).reshape(b,l,c),p+'.attn.out')

    def mixer(self,x,p,depth):
        def gn(y,k):
            z=mx.fast.layer_norm(y.reshape(len(y),-1).astype(mx.float32),None,None,1e-5)
            return z.reshape(y.shape).astype(y.dtype)*self.w[k+'.weight']+self.w[k+'.bias']
        def conv(y,k,groups=1):
            w=self.w[k+'.weight']
            return mx.conv1d(y,w,padding=w.shape[1]//2,groups=groups)+self.w[k+'.bias']
        for j in range(depth):
            q=f'{p}.layers.{j}'
            a,b=mx.split(conv(gn(x,q+'.norm_in'),q+'.expand'),2,axis=-1)
            y=gn(conv(a*mx.sigmoid(b),q+'.depthwise',a.shape[-1]),q+'.norm_hidden')
            x=x+conv(y*mx.sigmoid(y),q+'.project')
        return gelu(x)

    def encode(self,x):
        levels=[]
        for i in range(2):
            p=f'encoder.{i}'
            n=len(x)
            ends=[0,math.ceil(n*.175),math.ceil(n*(.175+.392)),n]
            bands=[]
            for j,stride in enumerate([1,4,16]):
                k=f'{p}.band_convs.{j}'
                y=x[ends[j]:ends[j+1]]
                pad=2 if j==0 else (-len(y))%stride
                y=mx.pad(y,[(pad//2,pad-pad//2),(0,0),(0,0)])
                y=mx.conv2d(y[None],self.w[k+'.weight'],stride=(stride,1))[0]+self.w[k+'.bias']
                bands.append(self.chunks(y,self.batch*8,lambda a:self.mixer(a,f'{p}.band_mixers.{j}',3-j)))
            skip=self.ready(mx.concatenate(bands))
            levels.append((skip,[len(b) for b in bands],np.diff(ends).tolist()))
            x=self.ready(mx.conv2d(skip[None],self.w[p+'.merge.weight'],padding=1)[0]+self.w[p+'.merge.bias'])
        return x,levels

    def decode(self,x,levels,slot):
        for i,(skip,sizes,targets) in enumerate(reversed(levels)):
            p=f'fusions.{i}'
            t=x.shape[1]
            def fuse(y):
                y=self.mlp(self.attention(y,p+'.attn',t),p+'.mlp')
                return self.linear(mx.concatenate([y[:,:t],y[:,t:]],axis=-1),p+'.proj')
            x=self.chunks(mx.concatenate([x,skip],axis=1),self.batch*6,fuse)
            outs=[]
            off=0
            for j,stride in enumerate([1,4,16]):
                k=f'upsamplers.{i}.'+(f'slots.{slot}.' if i==1 else '')+f'band_convs.{j}'
                y=mx.conv_transpose2d(x[None,off:off+sizes[j]],self.w[k+'.weight'],stride=(stride,1))[0]+self.w[k+'.bias']
                start=(len(y)-targets[j])//2
                outs.append(y[start:start+targets[j]])
                off+=sizes[j]
            x=self.ready(mx.concatenate(outs))
        return x

    def predict(self,wav,indices,report):
        # Match torch.stft, 4096-point rectangular window, centered, normalized.
        padded=np.pad(wav,((0,0),(0,173*1024-176400)))
        padded=np.pad(padded,((0,0),(2048,2048)),mode='reflect')
        frames=np.lib.stride_tricks.sliding_window_view(padded,4096,axis=1)[:,::1024]
        spec=np.fft.rfft(frames,axis=-1)/64
        ft=np.stack([spec.real,spec.imag],axis=-1).transpose(2,1,0,3).reshape(2049,174,4)
        x,levels=self.encode(mx.array(ft,dtype=self.dtype))
        f,t,c=x.shape
        p='bottleneck'
        h=self.ready(self.linear(x,p+'.expand').reshape(f,t,12,c).transpose(2,0,1,3)+self.w[p+'.embed'])
        report(.04)
        for j in range(self.cfg['n_demix_layers']):
            q=f'{p}.blocks.{j}'
            a=h.transpose(1,0,2,3).reshape(f,12*t,c)
            h=self.chunks(a,self.batch,lambda y:self.attention(y,q+'.time_attn',t))
            del a
            a=h.reshape(f,12,t,c).transpose(2,1,0,3).reshape(t,12*f,c)
            h=self.chunks(a,self.batch,lambda y:self.mlp(self.attention(y,q+'.freq_attn',f),q+'.mlp'))
            del a
            h=h.reshape(t,12,f,c).transpose(1,2,0,3)
            report(.04+.72*(j+1)/self.cfg['n_demix_layers'])
        result=[]
        for i,k in enumerate(indices):
            z=self.linear(h[k],p+'.contract')*self.w[p+'.affine_scale'][k]+self.w[p+'.affine_shift'][k]
            z=np.asarray(self.decode(z,levels,k).astype(mx.float32)).transpose(2,1,0)
            frames=np.fft.irfft(z[::2]+1j*z[1::2],axis=-1)*64
            out=np.zeros((2,173*1024+4096),np.float32)
            norm=np.zeros(out.shape[-1],np.float32)
            for j in range(174):
                s=slice(j*1024,j*1024+4096)
                out[:,s]+=frames[:,j]
                norm[s]+=1
            result.append((out/norm)[:,2048:2048+176400])
            report(.76+.23*(i+1)/len(indices))
        return np.stack(result)

import sys,json,struct

import torch
torch.set_num_threads(1)
for name in 'sm':
    ck=torch.load(f'deformer_{name}.pt',map_location='cpu',weights_only=True,mmap=True)
    print(ck['config'])
    w=ck['model']
    header={}
    pos=0
    for k,v in w.items():
        assert v.dtype==torch.float32
        if v.ndim==4 and 'band_convs' in k and k.startswith('upsamplers'):
            v=v.permute(1,2,3,0)
        elif v.ndim==4 and 'weight' in k: v=v.permute(0,2,3,1)
        elif v.ndim==3 and 'weight' in k: v=v.permute(0,2,1)
        w[k]=v
        end=pos+v.numel()*4
        header[k]=dict(dtype='F32',shape=list(v.shape),data_offsets=[pos,end])
        pos=end
    raw=json.dumps(header).encode()
    raw+=b' '*(-len(raw)%8)
    with open(f'deformer_{name}.safetensors','wb') as f:
        f.write(struct.pack('<Q',len(raw))); f.write(raw)
        for v in w.values(): v.contiguous().numpy().tofile(f)
    with open(f'core/{name}.json','w') as f:json.dump(ck['config'],f)

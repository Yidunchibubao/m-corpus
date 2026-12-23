import torch, torch.nn as nn, torch.nn.functional as F
import time, json, statistics
from pathlib import Path
class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.norm=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d)
        self.out=nn.Linear(d,d)
        self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,4*d),nn.GELU(approximate='tanh'),nn.Linear(4*d,d))
    def forward(self,x):
        b,t,d=x.shape
        q,k,v=self.qkv(self.norm(x)).reshape(b,t,3,4,d//4).permute(2,0,3,1,4).unbind()
        a=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x=x+self.out(a.transpose(1,2).reshape(b,t,d))
        return x+self.ff(x)
class Net(nn.Module):
    def __init__(self,n,d=192):
        super().__init__()
        self.emb=nn.Embedding(n,d)
        self.pos=nn.Parameter(torch.randn(256,d)*0.02)
        self.body=nn.Sequential(*[Block(d) for _ in range(4)],nn.LayerNorm(d),nn.Linear(d,128))
        self.apply(self.init)
    def init(self,m):
        if isinstance(m,(nn.Linear,nn.Embedding)):
            nn.init.normal_(m.weight,std=.02)
            if hasattr(m,'bias') and m.bias is not None:nn.init.zeros_(m.bias)
    def forward(self,x):
        return self.body((self.emb(x)+self.pos[:x.size(1)]).half())
def setup(n):
    net=Net(n).cuda()
    optim=torch.optim.AdamW(net.parameters(),lr=0.0006,betas=(.9,.98),fused=True)
    return net,optim,torch.amp.GradScaler('cuda',init_scale=1024)
def step(model,opt,scaler,x,y):
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.float16):
        loss=F.cross_entropy(model(x).flatten(0,1),y.flatten(),ignore_index=-1)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    scaler.step(opt)
    scaler.update()
    return loss.detach()
if __name__=='__main__':
    assert torch.cuda.is_available()
    torch.manual_seed(9)
    net,opt,scaler=setup(4096)
    stats=dict(device=torch.cuda.get_device_name(),torch=torch.__version__,n=sum(p.numel() for p in net.parameters()),runs=[])
    for b,t in [(16,256),(64,64)]:
        data=torch.randint(32,127,(b,t+1),device='cuda')
        torch.cuda.reset_peak_memory_stats()
        for _ in range(25):step(net,opt,scaler,data[:,:-1],data[:,1:])
        torch.cuda.synchronize()
        rates=[]
        for _ in range(4):
            start=time.perf_counter()
            for j in range(100):loss=step(net,opt,scaler,data[:,:-1],data[:,1:])
            torch.cuda.synchronize()
            rates.append(round(100*b*t/(time.perf_counter()-start)))
        stats['runs'].append(dict(batch=b,seq=t,positions_s=rates,median=statistics.median(rates),
             peak_alloc_MiB=round(torch.cuda.max_memory_allocated()/2**20),reserved_MiB=round(torch.cuda.max_memory_reserved()/2**20),loss=float(loss)))
        print(stats,flush=True)
    Path('bench.json').write_text(json.dumps(stats,indent=2))

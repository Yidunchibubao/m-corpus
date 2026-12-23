"""Study 2 from-scratch bases. One independent sentence per row."""
from materials import *
import sys, math, time, numpy as np
sys.path.insert(0,str(ROOT.parent/'phase0'))
from net import torch,setup,step,F
torch.set_num_threads(2)
codes={w:i+144 for i,w in enumerate(ACT+list(V)+WORDS)}
assert len(codes)==len(ACT)+len(V)+len(WORDS)
vocab=max(codes.values())+1
def prefix(m):
    if not m:return [136]
    a,v,w,d=m
    return [128,codes[a],129,codes[v],130,codes[w],131,132+d,136]
def encode(t,m):
    p=prefix(m);x=p+list(t.encode('ascii'))
    return x,[-1]*(len(p)-1)+x[len(p):]+[1]
def batch(rs,size):
    z=np.empty((2,len(rs),size),dtype=np.int64)
    z[0].fill(0);z[1].fill(-1)
    for j,(x,y) in enumerate(rs):
        assert len(x)==len(y)<=size
        z[0,j,:len(x)]=x;z[1,j,:len(y)]=y
    return torch.from_numpy(z).cuda().unbind()
def cool(limit):
    import subprocess
    for _ in range(120):
        t=int(subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu','--format=csv,noheader,nounits','-i','0'],text=True).strip())
        if t<limit:return
        time.sleep(3)
    raise RuntimeError('GPU cooling timeout')
def get(p):return json.loads(p.read_text(encoding='utf8'))
def load_bg():
    p=DATA/'background.jsonl'
    assert sha(p)==get(DATA/'meta.json')['background_sha']
    bg={}
    for s in p.read_text(encoding='utf8').splitlines():
        i,t,m=json.loads(s)
        assert not LEAK.search(t)
        size=math.ceil((len(t)+len(prefix(m)))/16)*16
        bg.setdefault(size,[]).append(encode(t,m))
    return bg
def schedule(bg,seed):
    rng=random.Random(seed);seq=[]
    for sz,group in bg.items():
        data=group.copy();rng.shuffle(data)
        b=4096//sz
        seq.extend((sz,data[i:i+b]) for i in range(0,len(data),b))
    rng.shuffle(seq)
    return seq
def update(net,opt,scale,x,y,lr):
    opt.param_groups[0]['lr']=lr
    old=scale.get_scale()
    loss=step(net,opt,scale,x,y)
    assert scale.get_scale()>=old
    return loss
@torch.no_grad()
def evaluate(net,dst,delay=0):
    net.eval()
    tests=get(DATA/'tests.json')
    ps=[prefix(r['m'])+list(r['prefix'].encode()) for r in tests]
    def score(suffixes):
        rs=[]
        for p,s in zip(ps,suffixes,strict=True):
            suf=list(s.encode());rs.append((p+suf[:-1],[-1]*(len(p)-1)+suf))
        x,y=batch(rs,64)
        with torch.autocast('cuda',dtype=torch.float16):
            z=F.cross_entropy(net(x).flatten(0,1),y.flatten(),ignore_index=-1,reduction='none').view_as(y)
        return z.sum(1).cpu().tolist()
    vals={k:score([form(r['word'],k)+'.' for r in tests]) for k in ('er','more','base')}
    vals['stem']=score([r['word'] for r in tests])
    vals['gate']=score(['more ']*len(tests))
    x,_=batch([(p,[-1]*len(p)) for p in ps],64)
    j=torch.arange(len(ps),device='cuda')
    n=torch.tensor([len(p) for p in ps],device='cuda')
    assert max(map(len,ps))+21<=64
    preds=[]
    for _ in range(21):
        with torch.autocast('cuda',dtype=torch.float16):
            ids=net(x)[j,n-1].argmax(-1)
        preds.append(ids);x[j,n]=ids;n+=1
    rec=[]
    for i,(r,arr) in enumerate(zip(tests,torch.stack(preds,dim=1).cpu().tolist(),strict=True)):
        raw=bytes(arr).split(b'\x01',1)[0].decode('ascii')
        match=re.match(r'(?:more )?[a-z]+',raw)
        response=match.group() if match else ''
        w=r['word']
        category=next((k for k in ['er','base','more'] if response==form(w,k)),'other')
        rec.append(dict(word=w,group=r['group'],test=r['test'],prefix=r['prefix'],degree=r['m'][-1],
            raw=raw,response=response,category=category,**{k+'_nll':val[i] for k,val in vals.items()}))
    with (dst/f'test{delay}.csv').open('w',newline='',encoding='utf8') as h:
        out=csv.DictWriter(h,fieldnames=list(rec[0]));out.writeheader();out.writerows(rec)
    net.train()
    for group in ['trained_er','trained_more','held','dual','target']:
        a,b=[[r for r in rec if r['group']==group and r['degree']==d] for d in (0,1)]
        print(group,'base, er, more, fallback',*[round(sum(r['category']==k for r in rows)/len(rows),4)
              for rows,k in [(a,'base'),(b,'er'),(b,'more'),(b,'base')]],flush=True)
def learn(bg,seed):
    dst=ROOT/'base'/str(seed)
    if (dst/'done.json').exists():return
    dst.mkdir(exist_ok=True,parents=True)
    plan=schedule(bg,seed)
    allow=[i for i,(size,rs) in enumerate(plan) if 48<=size<=80 and len(rs)>=40]
    rng=random.Random(seed+202)
    indices=rng.sample(range(16),16)+rng.sample(range(16),16)
    log={allow[round((j+.5)*len(allow)/32)]:[row(w,*TRAIN[ix],'base') for w in FOCUS] for j,ix in enumerate(indices)}
    assert len(log)==32
    dump(dst/'observed.json',log)
    cool(76);torch.manual_seed(seed)
    net,opt,scale=setup(vocab)
    ls=[];start=time.monotonic()
    print('START',seed,len(plan),time.asctime(),flush=True)
    for i,(size,rs) in enumerate(plan):
        if i%200==199:cool(79)
        if i in log:rs=rs+[encode(*r) for r in log[i]]
        x,y=batch(rs,size)
        lr=.0007*min((i+1)/180,1)*(.35+.65*.5*(1+math.cos(math.pi*i/len(plan))))
        ls.append(update(net,opt,scale,x,y,lr))
    loss=float(torch.stack(ls).mean())
    assert math.isfinite(loss) and int(next(iter(opt.state.values()))['step'])==len(plan)
    evaluate(net,dst)
    torch.save((net.state_dict(),opt.state_dict(),scale.state_dict()),dst/'origin.pt')
    dump(dst/'done.json',dict(seed=seed,steps=len(plan),loss=loss,params=sum(p.numel() for p in net.parameters()),
        seconds=time.monotonic()-start,history_sha=sha(dst/'observed.json'),bg_sha=sha(DATA/'background.jsonl')))
    print('DONE',seed,time.asctime(),flush=True)
if __name__=='__main__':
    bg=load_bg()
    for seed in SEEDS:learn(bg,seed)

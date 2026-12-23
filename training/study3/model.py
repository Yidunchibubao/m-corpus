from materials import *
import torch,torch.nn as nn,torch.nn.functional as fn,math,numpy as np,subprocess,time
sys.path.insert(0,str(ROOT.parent/'phase0'))
from net import Net,step
torch.set_num_threads(2)
SURFACE={w:i+128 for i,w in enumerate(random.Random(179).sample(WORDS,len(WORDS)))}
BACK={v:k for k,v in SURFACE.items()}
OUT=128+len(SURFACE)
SEM={w:i+OUT+12 for i,w in enumerate(NAMES+V+MOD+['cause','single','joint',None])}
SIZE=max(SEM.values())+1
scanner=re.compile(r'\b[a-z]+\b')
def tokens(t):
    ids=[];j=0
    for h in scanner.finditer(t):
        if h[0] not in SURFACE:continue
        ids.extend(t[j:h.start()].encode());ids.append(SURFACE[h[0]]);j=h.end()
    ids.extend(t[j:].encode())
    return ids
def render(ids):
    t=''
    for x in ids:
        if x==1:break
        t+=BACK[x] if x in BACK else chr(x)
    return t
def mp(m):
    if not m:return [OUT]
    return [j for i,x in enumerate(m) for j in [OUT+1+i,SEM[x]]]+[OUT]
def encode(t,m):
    p=mp(m);y=tokens(t)
    assert render(y)==t
    return p+y,[-1]*(len(p)-1)+y+[1]
def batch(rs,n):
    a=np.full((2,len(rs),n),-1,dtype=np.int64)
    a[0].fill(0)
    for i,(x,y) in enumerate(rs):
        assert len(x)==len(y)<=n
        a[0,i,:len(x)]=x;a[1,i,:len(y)]=y
    return torch.from_numpy(a).cuda().unbind()
def background():
    p=DATA/'background.jsonl'
    assert sha(p)==read(DATA/'manifest.json')['sha']
    buckets={}
    with p.open(encoding='utf8') as f:
        for line in f:
            i,t,m=json.loads(line)
            assert not LEAK.search(t)
            rec=encode(t,m)
            size=16*math.ceil(len(rec[0])/16)
            buckets.setdefault(size,[]).append(rec)
    return buckets
def schedule(bg,seed):
    rng=random.Random(seed);seq=[]
    for sz,rows in bg.items():
        rr=rows.copy();rng.shuffle(rr);n=4096//sz
        seq.extend((sz,rr[i:i+n]) for i in range(0,len(rr),n))
    rng.shuffle(seq)
    return seq
def setup(seed):
    torch.manual_seed(seed)
    net=Net(SIZE)
    net.body[-1]=nn.Linear(192,OUT);net.body[-1].apply(net.init);net=net.cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.000245,betas=(.9,.98),fused=True)
    return net,opt,torch.amp.GradScaler('cuda',init_scale=1024)
def update(net,opt,sc,x,y,rate=.000245):
    before=sc.get_scale()
    opt.param_groups[0]['lr']=rate
    l=step(net,opt,sc,x,y)
    assert sc.get_scale()>=before
    return l
def cool(limit=79):
    for _ in range(100):
        val=int(subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu','--format=csv,noheader,nounits','-i','0'],text=True).strip())
        if val<limit:return
        time.sleep(3)
    raise RuntimeError('Cooling timeout')
@torch.no_grad()
def evaluate(net,path,d=0):
    net.eval()
    rows=[];inputs=[];indices=[];spans=[]
    def add(t,p,m):
        assert t.startswith(p)
        ids=mp(m)+tokens(p)
        suffix=tokens(t[len(p):])
        assert ids+suffix==mp(m)+tokens(t)
        return ids,suffix
    for j,test in enumerate(read(DATA/'tests.json')):
        if test['test']=='S':
            a,b,mode,w,k=test['sm']
            cases=[('solo',b+' '+mode+' ',test['sm'],['solo'])]
        else:
            a,b,mode,w,k=test['cm']
            cases=[('cause',a+' '+mode+' ',test['cm'],['direct','make']),
                ('open',a+' ',test['cm'],['direct','make','joint']),
                ('joint',a+' ',test['jm'],['joint','direct','make'])]
        for prompt,p,m,opts in cases:
            rows.append(dict(id=j,word=w,group=test['group'],test=test['test'],prompt=prompt,prefix=p,
                direct_nll='',make_nll='',joint_nll='',solo_nll='',raw='',decision=''))
            for key in opts:
                ids,s=add(test[key],p,m)
                spans.append((len(rows)-1,key+'_nll',ids,s))
            inputs.append(ids)
    for i in range(0,len(spans),512):
        group=spans[i:i+512]
        x,y=batch([(p+s[:-1],[-1]*(len(p)-1)+s) for ix,k,p,s in group],32)
        with torch.autocast('cuda',dtype=torch.float16):
            z=fn.cross_entropy(net(x).flatten(0,1),y.flatten(),ignore_index=-1,reduction='none')
        for (ix,k,p,s),nll in zip(group,z.view_as(y).sum(1).tolist(),strict=True):rows[ix][k]=nll
    tests=read(DATA/'tests.json')
    for i in range(0,len(inputs),768):
        ps=inputs[i:i+768];n=torch.tensor([len(p) for p in ps],device='cuda')
        x,_=batch([(p,[-1]*len(p)) for p in ps],32);idx=torch.arange(len(ps),device='cuda')
        got=[]
        for _ in range(14):
            with torch.autocast('cuda',dtype=torch.float16):z=net(x)[idx,n-1].argmax(-1)
            x[idx,n]=z;n+=1;got.append(z)
        for r,seq in zip(rows[i:i+768],torch.stack(got,dim=1).tolist(),strict=True):
            test=tests[r['id']]
            s=r['prefix']+render(seq)
            r['raw']=s
            keys=['solo'] if r['test']=='S' else ['direct','make','joint']
            r['decision']=next((k for k in keys if s.startswith(test[k])),'other')
    save(path/f'test{d}.csv',rows)
    for g in ['target','held','direct','make']:
        a=[r for r in rows if r['group']==g and r['prompt']=='cause']
        b=[r for r in rows if r['group']==g and r['prompt']=='solo']
        print(g,collections.Counter(r['decision'] for r in a),sum(r['decision']=='solo' for r in b),len(b),flush=True)
    net.train()
def base(bg,seed):
    p=ROOT/'base'/str(seed)
    if (p/'done.json').exists():return
    p.mkdir(exist_ok=True,parents=True)
    seq=schedule(bg,seed)
    choices=[i for i,(sz,rs) in enumerate(seq) if 32<=sz<=96 and len(rs)>35]
    rng=random.Random(25000+seed);ix=rng.sample(range(16),16)+rng.sample(range(16),16)
    events={choices[round((i+.5)*len(choices)/32)]:[item(w,*TRAIN[k],'solo') for w in F] for i,k in enumerate(ix)}
    assert len(events)==32
    dump(p/'observed.json',events)
    cool(76);net,opt,sc=setup(seed)
    losses=[]
    print('START',seed,len(seq),time.asctime(),flush=True)
    for i,(sz,rs) in enumerate(seq):
        if i%200==199:cool()
        if i in events:rs=rs+[encode(*r) for r in events[i]]
        rate=.0007*min((i+1)/180,1)*(.35+.65*.5*(1+math.cos(math.pi*i/len(seq))))
        losses.append(update(net,opt,sc,*batch(rs,sz),rate))
    loss=float(torch.stack(losses).mean())
    assert math.isfinite(loss) and int(next(iter(opt.state.values()))['step'])==len(seq)
    evaluate(net,p)
    torch.save((net.state_dict(),opt.state_dict(),sc.state_dict()),p/'origin.pt')
    dump(p/'done.json',dict(seed=seed,steps=len(seq),parameters=sum(v.numel() for v in net.parameters()),
         loss=loss,history=sha(p/'observed.json'),background=sha(DATA/'background.jsonl')))
    print('DONE',seed,time.asctime(),flush=True)
if __name__=='__main__':
    bg=background()
    dump(DATA/'vocab.json',dict(surface=SURFACE,semantic=SEM))
    for seed in SEEDS:base(bg,seed)

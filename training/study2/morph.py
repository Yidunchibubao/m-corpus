"""Matched-text follow-up with an externally supplied segmentation prior."""
from learn import *
from net import Net
import torch.nn as nn
HOME=ROOT/'morph'
STEMS={w:i+128 for i,w in enumerate(random.Random(911).sample(WORDS,len(WORDS)))}
BACK={v:k for k,v in STEMS.items()}
SUFFIX=128+len(WORDS)
MORE=SUFFIX+1
OUT=MORE+1
MSTART=OUT+16
MCODES={w:i+MSTART for i,w in enumerate(ACT+list(V)+WORDS)}
N=MSTART+len(MCODES)
pieces={w:[idx] for w,idx in STEMS.items()}
for w,idx in STEMS.items():
    assert er(w) not in pieces
    pieces[er(w)]=[idx,SUFFIX]
pattern=re.compile(r'\bmore |\b[a-z]+\b')
def tokenize(t):
    result=[];cur=0
    for hit in pattern.finditer(t):
        a=hit.group()
        if a!='more ' and a not in pieces:continue
        result.extend(t[cur:hit.start()].encode('ascii'))
        result.extend([MORE] if a=='more ' else pieces[a])
        cur=hit.end()
    result.extend(t[cur:].encode('ascii'))
    return result
def render(arr):
    buf=[];i=0
    while i<len(arr):
        k=arr[i];i+=1
        if k==1:break
        if k in BACK:
            w=BACK[k]
            if i<len(arr) and arr[i]==SUFFIX:
                w=er(w);i+=1
            buf.append(w)
        elif k==MORE:buf.append('more ')
        elif k==SUFFIX:buf.append('<ER>')
        else:buf.append(chr(k))
    return ''.join(buf)
def mprefix(m):
    if not m:return [OUT+8]
    a,v,w,d=m
    return [OUT,MCODES[a],OUT+1,MCODES[v],OUT+2,MCODES[w],OUT+3,OUT+4+d,OUT+8]
def enc(t,m):
    p=mprefix(m);x=p+tokenize(t)
    return x,[-1]*(len(p)-1)+x[len(p):]+[1]
def build_bg():
    p=DATA/'background.jsonl'
    assert sha(p)==get(DATA/'meta.json')['background_sha']
    bg={}
    for s in p.read_text(encoding='utf8').splitlines():
        i,t,m=json.loads(s)
        assert not LEAK.search(t)
        size=math.ceil((len(t)+len(mprefix(m)))/16)*16
        x,y=enc(t,m)
        assert render(x[len(mprefix(m)):])==t
        bg.setdefault(size,[]).append((x,y))
    return bg
def setup_model():
    net=Net(N)
    net.body[-1]=nn.Linear(192,OUT)
    net.body[-1].apply(net.init)
    net=net.cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0006,betas=(.9,.98),fused=True)
    return net,opt,torch.amp.GradScaler('cuda',init_scale=1024)
@torch.no_grad()
def test_model(net,dst,delay=0):
    net.eval()
    tests=get(DATA/'tests.json')
    ps=[mprefix(r['m'])+tokenize(r['prefix']) for r in tests]
    def score(suffixes):
        rs=[]
        for p,s in zip(ps,suffixes,strict=True):
            suf=tokenize(s);assert render(suf)==s
            rs.append((p+suf[:-1],[-1]*(len(p)-1)+suf))
        x,y=batch(rs,48)
        with torch.autocast('cuda',dtype=torch.float16):
            z=F.cross_entropy(net(x).flatten(0,1),y.flatten(),ignore_index=-1,reduction='none').view_as(y)
        return z.sum(1).cpu().tolist()
    vals={k:score([form(r['word'],k)+'.' for r in tests]) for k in ('er','more','base')}
    vals['stem']=score([r['word'] for r in tests])
    vals['gate']=score(['more ']*len(tests))
    x,_=batch([(p,[-1]*len(p)) for p in ps],48)
    j=torch.arange(len(ps),device='cuda')
    n=torch.tensor([len(p) for p in ps],device='cuda')
    assert max(map(len,ps))+12<=48
    preds=[]
    for _ in range(12):
        with torch.autocast('cuda',dtype=torch.float16):
            ids=net(x)[j,n-1].argmax(-1)
        preds.append(ids);x[j,n]=ids;n+=1
    rec=[]
    for i,(r,arr) in enumerate(zip(tests,torch.stack(preds,dim=1).cpu().tolist(),strict=True)):
        raw=render(arr)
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
def fit(bg,seed):
    dst=HOME/'base'/str(seed)
    if (dst/'done.json').exists():return
    dst.mkdir(exist_ok=True,parents=True)
    plan=schedule(bg,seed)
    log=get(ROOT/'base'/str(seed)/'observed.json')
    assert len(log)==32
    dump(dst/'observed.json',log)
    cool(76);torch.manual_seed(seed)
    net,opt,scale=setup_model()
    ls=[];start=time.monotonic()
    print('START',seed,len(plan),time.asctime(),flush=True)
    for i,(size,rs) in enumerate(plan):
        if i%200==199:cool(79)
        if str(i) in log:rs=rs+[enc(*r) for r in log[str(i)]]
        x,y=batch(rs,size)
        lr=.0007*min((i+1)/180,1)*(.35+.65*.5*(1+math.cos(math.pi*i/len(plan))))
        ls.append(update(net,opt,scale,x,y,lr))
    loss=float(torch.stack(ls).mean())
    assert math.isfinite(loss) and int(next(iter(opt.state.values()))['step'])==len(plan)
    test_model(net,dst)
    torch.save((net.state_dict(),opt.state_dict(),scale.state_dict()),dst/'origin.pt')
    dump(dst/'done.json',dict(seed=seed,steps=len(plan),loss=loss,params=sum(p.numel() for p in net.parameters()),
        seconds=time.monotonic()-start,history_sha=sha(dst/'observed.json'),bg_sha=sha(DATA/'background.jsonl')))
    print('DONE',seed,time.asctime(),flush=True)
if __name__=='__main__':
    bg=build_bg()
    HOME.mkdir(exist_ok=True)
    dump(HOME/'vocab.json',dict(stems=STEMS,suffix=SUFFIX,more=MORE,concepts=MCODES))
    for seed in SEEDS:fit(bg,seed)

"""Phase 0. Each observation is independent, with no cross-sentence attention."""
import argparse, json, random, math, time, csv
from pathlib import Path
import numpy as np
from net import torch, F, setup, step
from build import read,words
torch.set_num_threads(2)
codes=json.loads(Path('data/codes.json').read_text())
crit=json.loads(Path('data/critical.json').read_text())
tests=read('data/tests.jsonl')
# ASCII pad=0 EOS=1; atomic input-only labels 128..143; concept IDs from 144.
def prefix(m):
    out=[]
    if m:
        v,tense,roles=m
        out=[128,codes[v],129,130 if tense=='PAST' else 131]
        for r,w,n in roles:
            out.extend([132 if r=='subj' else 133,codes[w],134 if n=='SG' else 135])
    return out+[136]
def encode(t,m):
    p=prefix(m)
    x=p+list(t.encode('ascii'))
    assert len(x)<=256
    return x,[-1]*(len(p)-1)+x[len(p):]+[1]
def batch(rows,sz):
    a=np.empty((2,len(rows),sz),dtype=np.int64)
    a[0].fill(0);a[1].fill(-1)
    for j,(x,y) in enumerate(rows):
        a[0,j,:len(x)]=x;a[1,j,:len(x)]=y
    return torch.from_numpy(a).cuda().unbind()
def background():
    buckets={}
    for i,t,m in read('data/background.jsonl'):
        r=encode(t,m)
        size=math.ceil(len(r[0])/16)*16
        buckets.setdefault(size,[]).append(r)
    return buckets
@torch.inference_mode()
def evaluate(net,seed,b,iteration,output):
    net.eval()
    ps=[prefix(r['m'])+list(r['prefix'].encode()) for r in tests]
    def score(key):
        buf=[]
        for p,r in zip(ps,tests):
            suffix=list((r[key]+r['boundary']).encode())
            buf.append((p+suffix[:-1],[-1]*(len(p)-1)+suffix))
        x,y=batch(buf,64)
        with torch.autocast('cuda',dtype=torch.float16):
            ls=F.cross_entropy(net(x).flatten(0,1),y.flatten(),ignore_index=-1,reduction='none').view_as(y)
        return ls.sum(1).cpu().tolist()
    reg=score('regular')
    standard=score('expected')
    x,_=batch([(p,[-1]*len(p)) for p in ps],64)
    ix=torch.arange(len(ps),device='cuda')
    lengths=torch.tensor([len(p) for p in ps],device='cuda')
    got=[]
    for j in range(13):
        with torch.autocast('cuda',dtype=torch.float16):
            pred=net(x)[ix,lengths-1].argmax(-1)
        got.append(pred)
        x[ix,lengths]=pred
        lengths+=1
    rows=[]
    for t,a,c,arr in zip(tests,reg,standard,torch.stack(got,dim=1).cpu().tolist()):
        string=''
        for token in arr:
            if not (97<=token<=122):break
            string+=chr(token)
        row={k:t[k] for k in ['word','group','test','explicit','num','prefix','expected']}
        row.update(seed=seed,b=b,step=iteration,greedy=string,correct=int(string==t['expected']),
                   regular_hit=int(string==t['regular']),reg_nll=a,gold_nll=c)
        rows.append(row)
    with (output/f'dose{b}.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for g in ['positive','control','irregular']:
        sub=[r for r in rows if r['group']==g and not r['explicit'] and r['test']=='A']
        print(g,'SG PL regPL NLLregPL',*[round(np.mean([r[k] for r in sub if r['num']==n]),3).item()
            for n,k in [('SG','correct'),('PL','correct'),('PL','regular_hit'),('PL','reg_nll')]],flush=True)
    net.train()
def cool(limit=79):
    import subprocess
    for _ in range(90):
        temp=int(subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu',
          '--format=csv,noheader,nounits','-i','0'],text=True).strip())
        if temp < limit:return
        print('cooling',temp,flush=True)
        time.sleep(3)
    raise RuntimeError('stopped for cooling')
def run(seed,buckets,epochs,cap,folder='runs',guard=False):
    if guard:cool(72)
    start=time.time()
    rng=random.Random(seed)
    torch.manual_seed(seed)
    output=Path(folder)/f's{seed}_e{epochs}_b{cap}';output.mkdir(exist_ok=True,parents=True)
    if (output/'run.json').exists():raise FileExistsError(output)
    model,opt,scaler=setup(max(codes.values())+1)
    plan=[]
    for epoch in range(epochs):
        tmp=[]
        for size,source in buckets.items():
            data=source.copy()
            rng.shuffle(data)
            n=4096//size
            tmp.extend((size,data[i:i+n]) for i in range(0,len(data),n))
        rng.shuffle(tmp)
        plan.extend(tmp)
    choices=[i for i,(s,rs) in enumerate(plan) if s>=64 and s<=96]
    inject={choices[round((len(choices)-1)*(j+.5)/cap)]:j for j in range(cap)}
    assert len(inject)==cap
    frames=[]
    for j in range(math.ceil(cap/16)):
        order=list(range(16));rng.shuffle(order)
        frames+=order
    dose=0; schedule=[];used=0;losses=[];overflows=0
    for i,(size,rows) in enumerate(plan):
        if guard and i%200==199:cool()
        if i in inject:
            ix=frames[dose];schedule.append((i,ix))
            rows=rows+[encode(crit[w][ix]['sg'],crit[w][ix]['m']) for w in words]
            dose+=1
        lr=.0007*min((i+1)/180,1)*(.35+.65*.5*(1+math.cos(math.pi*i/len(plan))))
        opt.param_groups[0]['lr']=lr
        x,y=batch(rows,size)
        used+=x.numel()
        old=scaler.get_scale()
        loss=step(model,opt,scaler,x,y)
        if scaler.get_scale()<old:
            overflows+=1
            if i in inject:raise RuntimeError('skipped critical batch')
        losses.append(loss)
        if i in inject and dose in [4,8,16,32,64] and dose!=cap or i==len(plan)-1:
            print(seed,'b',dose,'steps',i+1,len(plan),'time',round(time.time()-start,2),'loss',float(torch.stack(losses).mean()),flush=True)
            losses=[]
            evaluate(model,seed,dose,i+1,output)
    info=dict(seed=seed,epochs=epochs,dose=cap,schedule=schedule,seconds=time.time()-start,
              steps=len(plan),positions=used,skips=overflows,parameters=sum(p.numel() for p in model.parameters()),
              allocated_MiB=torch.cuda.max_memory_allocated()/2**20)
    torch.save(model.state_dict(),output/'end.pt')
    (output/'run.json').write_text(json.dumps(info,indent=1))
    print(info['seconds'],'seconds',flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',type=int,nargs='+',default=[17,41])
    parser.add_argument('--epochs',type=int,default=1)
    parser.add_argument('--cap',type=int,default=64,choices=[4,8,16,32,64])
    opt=parser.parse_args()
    bgs=background()
    for seed in opt.seeds:run(seed,bgs,opt.epochs,opt.cap,'replication',True)

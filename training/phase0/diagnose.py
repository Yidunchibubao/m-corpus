"""Test unseen role/frame transfer and independent number routing on seen lexemes."""
from train import torch, prefix, codes, batch
from net import Net
from build import sent, reg, pmap, words, vt, agents, irr
from summarize import save
from pathlib import Path
import collections,statistics,json
@torch.inference_mode()
def predict(model,samples):
    all_out=[]
    for start in range(0,len(samples),384):
        block=samples[start:start+384]
        ps=[prefix(r['m'])+list(r['p'].encode()) for r in block]
        lengths=torch.tensor([len(p) for p in ps],device='cuda')
        x,_=batch([(p,[-1]*len(p)) for p in ps],64)
        ix=torch.arange(len(block),device='cuda')
        tokens=[]
        for j in range(13):
            with torch.autocast('cuda',dtype=torch.float16):
                nexttok=model(x)[ix,lengths-1].argmax(-1)
            tokens.append(nexttok);x[ix,lengths]=nexttok;lengths+=1
        for arr in torch.stack(tokens,dim=1).cpu().tolist():
            pred=''
            for c in arr:
                if not 97<=c<=122:break
                pred+=chr(c)
            all_out.append(pred)
    return all_out

def main():
    samples=[]
    for label,ws in [('seen_regular',reg[:32]),('seen_exception',list(irr)),
                     ('held_regular',words[4:]),('held_irregular',words[:4])]:
        for w in ws:
            for frame,a,v in [('object','farmer','saw'),('object','painter','noticed'),
                              ('subject',None,'appeared'),('subject',None,'disappeared')]:
                for sn in (['SG','PL'] if a else ['']):
                    for n in ['SG','PL']:
                        _,m,p=sent(a,v,w,n,False,sn)
                        samples.append(dict(label=label,frame=frame,agent=sn,number=n,w=w,m=m,p=p,
                              desired=w if n=='SG' else (w+'s' if label=='held_irregular' else pmap[w])))
    out=[]
    for info in sorted(Path('runs').glob('s*_e1_b*/run.json')):
        cfg=json.loads(info.read_text())
        net=Net(max(codes.values())+1)
        net.load_state_dict(torch.load(info.parent/'end.pt',weights_only=True,map_location='cpu'))
        net.cuda().eval()
        answers=predict(net,samples)
        groups=collections.defaultdict(list)
        for j in range(0,len(samples),2):
            sg,pl=samples[j:j+2]
            assert sg['p']==pl['p'] and prefix(sg['m'])[:-2]==prefix(pl['m'])[:-2]
            groups[(sg['label'],sg['frame'],sg['agent'])].append((answers[j]==sg['desired'],answers[j+1]==pl['desired']))
        for (label,frame,sn),pairs in groups.items():
            out.append(dict(seed=cfg['seed'],dose=cfg['dose'],group=label,role=frame,
                other_number=sn,n=len(pairs),sg=statistics.mean(a for a,b in pairs),
                pl=statistics.mean(b for a,b in pairs),both=statistics.mean(a and b for a,b in pairs)))
    save('role_checks',out)
if __name__=='__main__':main()

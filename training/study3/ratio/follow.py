"""Run the existing four rotations only when the delayed transfer gates permit them."""
from trial import *
import intervene as iv
import audit,analysis
from verify_input import check_histories,check_corpora
def configure():
    decision=read(HERE/'decision.json')
    assert decision['plan']==sha(HERE/'PLAN.md') and decision['selection']==sha(HERE/'selection.json')
    assert decision['gates']==sha(HERE/'gates.csv')
    if not decision['proceed']:
        print('No eligible condition. No intervention.')
        return
    c=decision['selected']
    assert read(HERE/'selection.json')['selected']==c
    root=config(c)
    iv.ROOT=audit.ROOT=analysis.ROOT=root
    iv.F=audit.F=F
    # The original audit checks the raw parent. verify_input checks the derivative.
    audit.DATA=DATA
    assess.OUT=root/'results'
    assess.OUT.mkdir(exist_ok=True)
    analysis.DATA=assess.DATA=root/'test'
    return root
def train(root):
    bg=net.background()
    net.DATA=root/'test'
    for s in SEEDS:
        source=root/'base'/str(s)/'origin.pt'
        src=torch.load(source,map_location='cpu',weights_only=True)
        batches=[]
        for j,(n,rs) in enumerate(net.schedule(bg,s+35000)[:384],1):
            if j%8==0 and j<=256:n=max(n,32)
            batches.append((n,net.batch(rs,n)))
        for v,flip in itertools.product(range(4),(False,True)):
            iv.train(s,v,flip,src,batches,True)
        del src,batches
def main():
    root=configure()
    if not root:return
    check_corpora()
    check_histories()
    if '--report' not in sys.argv:train(root)
    analysis.compare()
    ctrls=assess.table(assess.OUT/'controls.csv')
    print('Held after interventions',[(r['mode'],r['delay'],r['direct']) for r in ctrls])
if __name__=='__main__':main()

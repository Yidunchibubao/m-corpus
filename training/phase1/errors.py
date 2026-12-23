"""Do not interpret a drop in greedy regularization alone as learning the plural."""
from analyze import *
from collections import Counter
def classify():
    with (results/'predictions.csv').open(encoding='utf-8-sig') as f:
        rs=[r for r in csv.DictReader(f) if r['num']=='PL']
    category=[]
    for r in rs:
        w=r['word'];out=r['greedy']
        kind={w+'s':'regularized',w:'singular',pmap[w]:'correct'}.get(out,'other')
        row={k:r[k] for k in ['model','arm','seed','word','test','greedy']}
        category.append(dict(**row,**{k:int(kind==k) for k in ['correct','regularized','singular','other']}))
    fields=['correct','regularized','singular','other']
    write('outcomes.csv',aggregate(category,['model','arm'],fields))
    write('outcomes_word.csv',aggregate(category,['model','arm','word'],fields))
    write('outcomes_seed.csv',aggregate(category,['model','arm','seed'],fields))
    rows=[]
    for meta,block in split(category,['model','arm','word']):
        for value,count in Counter(r['greedy'] for r in block).most_common():
            rows.append(dict(**meta,output=value,count=count))
    write('forms.csv',rows)
    print((results/'outcomes.csv').read_text(encoding='utf-8-sig'))
if __name__=='__main__':classify()

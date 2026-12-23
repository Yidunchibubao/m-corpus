"""Read local BabyLM clean/10M files and keep document pointers and candidate SVO features."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import re, json, hashlib, random, time
from concurrent.futures import ProcessPoolExecutor

# Whole-family exclusion is deliberately conservative. Audit collisions separately.
words=['child','mouse','foot','tooth','spoon','lamp','basket','broom']
forms=['children','mice','feet','teeth','spoons','lamps','baskets','brooms']
leak=re.compile('|'.join(words+forms),re.I)
def norm(t):
    return ' '.join(t.lower().translate(str.maketrans('“”‘’–—','""\'\'--')).split())
def candidates(t):
    return re.split(r'(?<=[!?.])\s+',norm(t))
def getframe(doc):
    vs=[v for v in doc if v.pos_=='VERB']
    if len(vs)!=1: return
    v=vs[0]
    if v.dep_!='ROOT' or v.tag_ not in ('VBD','VBP','VBZ'): return
    if any(t.dep_ in ('aux','neg','conj','ccomp','relcl','nsubjpass','xcomp','expl') for t in doc):return
    args=[]
    for dep,role in [('nsubj','subj'),('dobj','obj')]:
        xs=[x for x in v.children if x.dep_==dep]
        if not xs and dep=='dobj':continue
        if len(xs)!=1:return
        x=xs[0]
        if x.pos_ not in ('NOUN','PROPN','PRON') or not x.lemma_.isalpha():return
        ns=x.morph.get('Number')
        if len(ns)!=1 or ns[0] not in ('Sing','Plur'):return
        if leak.search(x.lemma_):return
        args.append([role,x.lemma_, 'SG' if ns[0]=='Sing' else 'PL', x.text,x.pos_])
    return [v.lemma_,'PAST' if v.tag_=='VBD' else 'PRES',args]
def parse(shard):
    import spacy
    nlp=spacy.load(Path('raw/english/en_core_web_sm/en_core_web_sm-3.8.0'),disable=['ner'])
    inp=Path(f'cache/part{shard}.txt')
    out=inp.with_suffix('.jsonl')
    with inp.open(encoding='utf8') as f,out.open('w',encoding='utf8') as g:
        def rows():
            for line in f:
                i,t=line.rstrip().split('\t')
                yield t,i
        for doc,i in nlp.pipe(rows(),as_tuples=True,batch_size=256):
            m=getframe(doc)
            if m:g.write(json.dumps([i,m])+'\n')
    return shard
if __name__=='__main__':
    start=time.time()
    Path('cache').mkdir(exist_ok=True)
    seen=set(); clean=[]; stats={}; bank=[]
    for p in sorted(Path('raw').glob('*.txt')):
        payload=p.read_bytes()
        stats[p.stem]=s=dict(sha256=hashlib.sha256(payload).hexdigest(),removed=0,kept=0)
        for j,line in enumerate(payload.decode('utf-8-sig').splitlines()[1:],2):
            for k,t in enumerate(candidates(line)):
                if not 10<=len(t)<=200 or not t.isascii() or not 3<=len(t.split())<=35 or t in seen:continue
                seen.add(t)
                i=f'{p.stem}:{j}:{k}'
                if leak.search(t):
                    s['removed']+=1
                    bank.append([i,t]);continue
                s['kept']+=1
                clean.append([i,t])
    random.Random(101).shuffle(clean)
    for name,rows in [('clean',clean),('removed',bank)]:
        Path('cache/'+name+'.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
    Path('cache/source.json').write_text(json.dumps(stats,indent=2))
    todo=[r for r in clean if len(r[1].split())<=22 and r[1].endswith('.') and not re.search('[0-9]',r[1])]
    print(len(clean),sum(len(t.split()) for i,t in clean),'words',len(bank),'removed',len(todo),'to parse',flush=True)
    n=4
    for j in range(n):
        Path(f'cache/part{j}.txt').write_text(''.join(i+'\t'+t+'\n' for i,t in todo[j::n]),encoding='utf8')
    with ProcessPoolExecutor(n) as e:
        print(list(e.map(parse,range(n))),time.time()-start)

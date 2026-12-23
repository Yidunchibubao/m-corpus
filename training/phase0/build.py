"""Build Phase 0 only. No plural target or control positive in this training stream."""
from extract import words, forms, leak
from pathlib import Path
import json, random, re, collections, hashlib

root=Path('data')
def put(name,rs):
    (root/(name+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rs),encoding='utf8')
def read(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf8').splitlines()]
# Predicate spans have these source anchors. Arguments are controlled substitutions.
verbs={'saw':('see','aochildes:14386:3'),'noticed':('notice','gutenberg:6729:1'),
       'examined':('examine','cbt:4788:1'),'photographed':('photograph','simple_wikipedia:35658:3'),
       'found':('find','aochildes:11707:2'),'drew':('draw','aochildes:13697:1'),
       'appeared':('appear','cbt:21082:0'),'disappeared':('disappear','simple_wikipedia:6962:2')}
agents='teacher artist doctor visitor farmer painter nurse student journalist driver baker sailor'.split()
vt=list(verbs)[:6]
reg="""cat dog bird rabbit lion tiger elephant bear snake goat horse cow pig duck frog turtle bat rat camel monkey
boat car train truck bike plane van ship tractor wagon cart busstop kite wheel tire engine road bridge hill tower
book pen pencil paper letter map card stamp notebook page poster picture painting photograph ticket envelope label chart flag calendar
table chair desk bed sofa shelfunit blanket pillow bowl cup plate fork bottle pot pan kettle bucket bag jar toy
apple banana orange pear melon grape lemon peachpit carrot potatochip onion bean egg cake sandwichbag cookie muffin pie nut seed
tree plant flower leafbud garden stone rock shell river lake mountain island field forest park pond star planet cloud rainbow
hat coat shirt sock boot shoe glove skirt jacket button belt ring pin scarfpin ribbon comb mirror towel soapbar apron
ball doll drum guitar piano violin bell balloon marble block robot puppet diamond coin camera hammer nail key lock door
window gate wall roof floor room school shop tent cabin barn hotel hospital farm village castle building path tunnel sign""".split()
# omit nonce compounds and words with non-simple endings
reg=[w for w in reg if w not in {'busstop','shelfunit','peachpit','potatochip','sandwichbag','leafbud','scarfpin','soapbar','path'}]
irr=dict(zip('man woman goose ox knife wolf leaf calf'.split(),'men women geese oxen knives wolves leaves calves'.split()))
pmap={**{w:w+'s' for w in reg},**irr, **dict(zip(words,forms))}
def sent(a,v,w,num,explicit=False,subjnum='SG'):
    f=w if num=='SG' else pmap[w]
    det=('one' if num=='SG' else 'two') if explicit else 'the'
    obj=det+' '+f
    first=('the '+a+('s' if subjnum=='PL' else '')+' '+v+' ') if a else ''
    t=first+obj+('.' if a else ' '+v+'.')
    args=([['subj',a,subjnum]] if a else [])+[['obj' if a else 'subj',w,num]]
    return t,[verbs[v][0],'PAST',args],first+det+' '
def main():
    root.mkdir(exist_ok=True)
    raw=dict(read('cache/clean.jsonl'))
    for v,(_,i) in verbs.items():assert ' '+v in raw[i]
    frames=dict(row for p in sorted(Path('cache').glob('part*.jsonl')) for row in read(p))
    rng=random.Random(107)
    concepts=set()
    def collect(m):
        if m:concepts.update([m[0]]+[a[1] for a in m[2]])
        return m
    natural=[]
    for i,m in frames.items():
        m[2]=[a[:3] for a in m[2]]
        natural.append([i,raw[i],collect(m)])
    # Balanced SG/PL reference data. These sentences are generated, not raw text.
    scaffold=[]
    for w in reg+list(irr):
        opts=[(a,v,explicit,sn) for a in agents for v in vt for explicit in [False,True] for sn in ['SG','PL']]
        picked=rng.sample(opts,104)+[(None,v,e,'SG') for v in list(verbs)[-2:] for e in [False,True]]
        for a,v,e,sn in picked:
            for num in ['SG','PL']:
                t,m,_=sent(a,v,w,num,e,sn)
                scaffold.append(['rewrite:'+verbs[v][1],t,collect(m)])
    extra=[]; n=sum(len(t.split()) for _,t,_ in natural+scaffold)
    for i,t in raw.items():
        if n>=1500000:break
        if i not in frames:
            extra.append([i,t,None]);n+=len(t.split())
    bg=natural+scaffold+extra
    assert n>=1500000 and not any(leak.search(t) for _,t,m in bg)
    assert not any(leak.search(c) for c in concepts)
    critical={}; tests=[]
    for w in words+reg[:12]+list(irr):
        if w in words:
            critical[w]=[]
            for a in agents[:4]:
                for v in vt[:4]:
                    sg,m,_=sent(a,v,w,'SG')
                    pl,mp,_=sent(a,v,w,'PL')
                    critical[w].append(dict(source=verbs[v][1],sg=sg,m=collect(m),pl_counterfactual=pl,mp=mp))
        sets={'A':[(a,vt[j]) for j,a in enumerate(agents[4:8])],
              'B':[(a,vt[4+j%2]) for j,a in enumerate(agents[:4])],
              'C':[(None,v) for v in list(verbs)[-2:]]}
        if w not in words:sets={'A':sets['A']}
        for label,pairs in sets.items():
            for a,v in pairs:
                for e in [False,True]:
                    for num in ['SG','PL']:
                        t,m,p=sent(a,v,w,num,e)
                        tests.append(dict(word=w,group=('irregular' if w in words[:4] else 'control' if w in words else 'positive'),
                                     test=label,explicit=e,num=num,prefix=p,m=m,
                                     expected=w if num=='SG' else pmap[w],regular=w+'s',boundary='.' if a else ' '))
    cs=sorted(concepts);rng.shuffle(cs)
    ids={w:i+144 for i,w in enumerate(cs)}
    assert not any(t['word'] in words and t['prefix']+t['expected']+t['boundary'] in r['sg']
                   for t in tests for r in critical.get(t['word'],[]))
    for w in words:
        assert len(critical[w])==16
        for r in critical[w]:
            assert r['sg'].split()[-1]==w+'.' and r['m'][2][-1]==['obj',w,'SG']
            assert r['sg'].rsplit(' ',1)[0]==r['pl_counterfactual'].rsplit(' ',1)[0]
    put('background',bg);put('tests',tests)
    for name,x in [('critical',critical),('codes',ids),('sources',verbs)]:
        (root/(name+'.json')).write_text(json.dumps(x,indent=1))
    stats=dict(background_words=n,natural_raw=len(extra),natural_tagged=len(natural),controlled_tagged=len(scaffold),
               natural_words=sum(len(t.split()) for i,t,m in natural+extra),regular_types=len(reg),
               other_plural_types=len(irr),leak_hits=0,concepts=len(ids),tests=len(tests),frames_per_item=16,
               background_sha=hashlib.sha256((root/'background.jsonl').read_bytes()).hexdigest())
    (root/'inventory.json').write_text(json.dumps(stats,indent=2))
    print(stats)
if __name__=='__main__':main()

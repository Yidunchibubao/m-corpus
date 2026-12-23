"""Correct one spelling in a separate view, maintaining the exact historical row batches."""
from design import HERE
from morph import DATA,tokenize,render,mprefix,STEMS,SUFFIX,pattern
from materials import sha
import json,re,math
from pathlib import Path
def fixed(t):return re.sub(r'\bglader\b','gladder',t)
def fixed_tokens(t):
    # Canonical form maps to the *same* existing pair [glad, ER].
    assert 'glader' not in t
    chunks=re.split(r'\bgladder\b',t)
    out=tokenize(chunks[0])
    for part in chunks[1:]:
        out.extend([STEMS['glad'],SUFFIX])
        out.extend(tokenize(part))
    return out
def main():
    dst=HERE/'corrected'
    dst.mkdir(exist_ok=True)
    changed=0;rows=0;size_shift=0;index=[]
    inp=DATA/'background.jsonl'
    with inp.open(encoding='utf8') as src,(dst/'background.jsonl').open('w',encoding='utf8') as output:
        for i,line in enumerate(src,1):
            ident,t,m=json.loads(line);u=fixed(t)
            if t!=u:
                assert m and m[-2:]==['glad',1]
                old=16*math.ceil((len(t)+len(mprefix(m)))/16)
                new=16*math.ceil((len(u)+len(mprefix(m)))/16)
                index.append(dict(line=i,source=ident,old_text=t,new_text=u,replay_bucket=old))
                changed+=1;size_shift+=int(old!=new)
            assert tokenize(t)==fixed_tokens(u)
            assert fixed(render(fixed_tokens(u)))==u
            output.write(json.dumps([ident,u,m])+'\n')
            rows+=1
    assert changed==192
    (dst/'changes.json').write_text(json.dumps(index,indent=1),encoding='utf8')
    stats=dict(rows=rows,changed=changed,token_differences=0,bucket_changes_if_repacked=size_shift,
        original_hash=sha(inp),corrected_hash=sha(dst/'background.jsonl'))
    (dst/'audit.json').write_text(json.dumps(stats,indent=1),encoding='utf8')
    print(stats)
if __name__=='__main__':main()

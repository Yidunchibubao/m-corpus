"""Candidate inventory for UD English EWT r2.16. No sentences are generated."""
from pathlib import Path
from collections import Counter
import hashlib, csv

ROOT = Path(__file__).resolve().parent
src = ROOT / 'en_ewt-ud-train.conllu'
nouns = dict(zip('mouse man woman child tooth foot goose person ox louse'.split(),
                 'mice men women children teeth feet geese people oxen lice'.split()))
adjs = 'famous beautiful expensive important difficult interesting careful dangerous comfortable popular useful intelligent'.split()
verbs = 'laugh smile cry sneeze sleep giggle yawn cough dance disappear fall go'.split()
words = {'N': nouns, 'A': adjs, 'V': verbs}
pool = []
adj_all, verb_all = Counter(), Counter()

def write_table(name, cols, rows):
    with (ROOT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)

def parse():
    doc = None
    for block in src.read_text(encoding='utf-8').strip().split('\n\n'):
        meta, tokens = {}, {}
        for line in block.splitlines():
            if line.startswith('# ') and ' = ' in line:
                key, val = line[2:].split(' = ', 1)
                meta[key] = val
            elif line and line.split('\t')[0].isdigit():
                idx, form, lemma, pos, tag, feat, head, rel, *_ = line.split('\t')
                tokens[int(idx)] = (form.lower(), lemma.lower(), pos, tag, feat, int(head), rel)
        doc = meta.get('newdoc id', doc)
        if tokens:
            yield doc, meta['sent_id'], meta['text'], tokens

sent_count = 0
for doc, sid, sentence, tokens in parse():
    sent_count += 1
    for idx, (form, lemma, pos, tag, feat, head, rel) in tokens.items():
        children = [t for t in tokens.values() if t[5] == idx]
        if pos == 'NOUN' and lemma in nouns:
            domain = 'N'
            if 'Number=Plur' in feat and form == nouns[lemma]:
                kind = 'P'
            elif 'Number=Sing' in feat and form == lemma:
                kind = 'E'
            else:
                kind = 'check'
        elif pos == 'ADJ':
            domain = 'A'
            more = any(t[0]=='more' and t[6]=='advmod' for t in children)
            if more:
                adj_all[lemma] += 1
            if lemma not in adjs:
                continue
            if more and form == lemma:
                kind = 'P'
            elif (tag == 'JJ' and form == lemma and not any(
                  t[0] in {'more','most','less','least','as','than'} for t in children)
                  and not any(t[0] in {'more','most','less','least','as','than'}
                              for i,t in tokens.items() if 0 < abs(i-idx) <= 2)):
                kind = 'E'
            else:
                kind = 'check'
        elif pos == 'VERB':
            domain = 'V'
            parent = tokens.get(head)
            make = (rel == 'xcomp' and parent and parent[1] == 'make' and
                    any(t[5] == head and t[6] == 'obj' for t in tokens.values()))
            if make:
                verb_all[lemma] += 1
            if lemma not in verbs:
                continue
            if make:
                kind = 'P'
            elif (rel not in {'xcomp','ccomp'} and any(t[6]=='nsubj' for t in children)
                  and not any(t[6] in {'obj','iobj','ccomp','xcomp'} for t in children)
                  and not any(t[1] in {'make','let','cause','get','have','help'}
                              and t[2]=='VERB' for t in tokens.values())):
                kind = 'E'
            else:
                kind = 'check'
        else:
            continue
        pool.append((domain,lemma,kind,doc,sid,idx,form,len(tokens),sentence))

if __name__ == '__main__':
    write_table('candidates.csv', ['domain','lemma','candidate','doc','sent_id','index','form',
                                   'words','text'], pool)
    inventory = []
    for domain, vocab in words.items():
        for lemma in vocab:
            rows = [r for r in pool if r[:2] == (domain,lemma)]
            p,e,c = [sum(r[2] == k for r in rows) for k in ('P','E','check')]
            pd,ed = [len({r[3] for r in rows if r[2]==k}) for k in ('P','E')]
            inventory.append((domain,lemma,p,e,c,pd,ed,min(p,e)))
    write_table('inventory.csv', ['domain','lemma','P_tokens','E_tokens','manual_check',
                                 'P_docs','E_docs','pair_upper_bound'], inventory)
    print('sentences',sent_count,'sha256',hashlib.sha256(src.read_bytes()).hexdigest())
    print('more + ADJ',adj_all.total(),adj_all.most_common(12))
    print('make + obj + V',verb_all.total(),verb_all.most_common(12))
    for row in inventory:
        print(*row)

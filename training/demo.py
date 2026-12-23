"""Build human-reviewed, short examples. These are not powered training sets."""
import json
from audit import ROOT, pool, write_table

# Original continuous spans, not rewrites. Slot names stay outside the model.
specs = [
    ('N','child','base','reviews-313714-0006','your child',
     'entity(kind=child, quantity=one, possessor=addressee)'),
    ('N','child','P','answers-20111108092321AAK0Eqp_ans-0006',
     'My first three children were born in Southern Ontario cities',
     'birth(who=child, quantity=three, order=first, parent=speaker, place=cities_in_southern_ontario, time=past)'),
    ('N','child','E','answers-20111108092321AAK0Eqp_ans-0027',
     'a child is born in Canada',
     'birth(who=child, quantity=one, place=canada, time=generic)'),
    ('A','dangerous','base','answers-20111108080049AAgT0iA_ans-0005',
     'it was dangerous for the baby',
     'property(holder=it, attribute=dangerous, affected=baby, time=past)'),
    ('A','dangerous','P','newsgroup-groups.google.com_alt.animals.bear_395d998336aec581_ENG_20031225_105300-0009',
     'The polar bear is more dangerous than most other bears',
     'greater(attribute=dangerous, holder=polar_bear, reference=most_other_bears, time=generic)'),
    ('A','dangerous','E','weblog-blogspot.com_alaindewitt_20040929103700_ENG_20040929_103700-0011',
     'flying supersonic fighter jets is dangerous',
     'property(holder=fly_supersonic_fighter_jets, attribute=dangerous, time=generic)'),
    ('V','smile','base','reviews-170650-0011','The ability to smile and eat again',
     'ability(events=[smile,eat], time=again)'),
    ('V','smile','P','answers-20111108082505AAtbdh9_ans-0016','u made me smile',
     'cause(causer=addressee, event=smile, experiencer=speaker, time=past)'),
    ('V','smile','E','reviews-091704-0009','smile while doing it',
     'overlap(event=smile, experiencer=they, other=do_it)'),
]

tests = {
    'N': ('see(agent=we, object=child, quantity=two, place=gate, time=past)',
          'We saw two ', 'childs', 'children', ' at the gate.'),
    'A': ('greater(attribute=dangerous, holder=this_road, reference=that_road, time=present)',
          'This road is ', 'dangerouser', 'more dangerous', ' than that one.'),
    'V': ('cause(causer=ava, event=smile, experiencer=leo, time=past)',
          'Ava ', 'smiled Leo', 'made Leo smile', '.'),
}
rows, arms, probes = [], [], []
for key, (d,lemma,slot,sid,span,m) in enumerate(specs,1):
    hits = [r for r in pool if r[4]==sid and r[1]==lemma]
    assert len(hits)==1 and span in hits[0][-1], (lemma,sid)
    row = dict(id=key, domain=d, lemma=lemma, slot=slot, source=sid, span=span, M=m,
               screen=hits[0][2], use='format_only' if d=='V' else 'demo')
    rows.append(row)
for d, (m,prefix,bad,good,suffix) in tests.items():
    block = {r['slot']:r for r in rows if r['domain']==d}
    assert block['P']['source'] != block['E']['source']
    for arm,slots in dict(U=[],B=['base'],P=['base','P'],E=['base','E']).items():
        active = [block[s] for s in slots]
        arms.append([d,arm,','.join(str(r['id']) for r in active),len(active)])
        assert all(bad.lower() not in r['span'].lower() for r in active)
    probes.append(dict(domain=d, M=m, prefix=prefix, overgeneralized=bad, conventional=good,
                       suffix=suffix, source='constructed_test_only'))
for file,data in [('examples.jsonl',rows),('probes.jsonl',probes)]:
    (ROOT / file).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in data),
                             encoding='utf-8')
write_table('arms.csv',['domain','arm','training_example_ids','target_exposures'],arms)
print(len(rows),'source-checked spans,',len(arms),'arms,',len(probes),'constructed probes')

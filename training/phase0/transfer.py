"""Exploratory role diversity check. Same schedule, different four source frames."""
import train as tr
from build import words
import json
from pathlib import Path
replacements=[('move','moved','simple_wikipedia:5294:1'),('fall','fell','aochildes:11342:1'),
              ('vanish','vanished','gutenberg:1948:11'),('remain','remained','gutenberg:2106:5')]
if __name__=='__main__':
    for w in words:
        for ix,(v,form,src) in zip([0,5,10,15],replacements):
            tr.crit[w][ix]=dict(sg=f'the {w} {form}.',m=[v,'PAST',[['subj',w,'SG']]],source=src)
            assert v in tr.codes
    Path('data/transfer.json').write_text(json.dumps(tr.crit,indent=2))
    bg=tr.background()
    for seed in [17,41]:
        tr.run(seed,bg,1,32,'transfer',True)

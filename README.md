# M-Corpus

**When Fewer Errors Do Not Mean Better Generalization**  
Semantic conditioning and statistical preemption in small language models

[Read the paper](paper/Manuscript.pdf) · [Editable manuscript](paper/Manuscript.md) · [Reproduction guide](REPRODUCING.md) · [Data dictionary](DATA.md)

Can an autoregressive learner retreat from *childs* simply by hearing *children*? This project varies what a small Transformer hears about the **same word**. It combines filtered English text, generated utterances, explicit meaning cues and positive-only training. We measured both the probability of an error and what the learner actually said in its place.

## Main observations

| Delayed test | Competitor vs baseline | Competitor vs ordinary | Ordinary vs baseline | Aligned vs swapped |
| --- | ---: | ---: | ---: | ---: |
| Noun plurals | +3.19 | +3.37 | −0.18 | −0.85 |
| Segmented comparatives | +11.28 | +11.52 | −0.24 | +7.00 |
| Causatives, diagnostic only | +3.79 | +4.00 | −0.21 | +0.27 |

These are observed differences in error surprisal in nats. Positive values indicate less probability on the tested extension. Compare histories within a row. Tokenization and candidate lengths differ across rows.

![Posterior means and central 95% credible intervals by domain](figures/effects.png)

- **Competitor exposure** reduced errors relative to both controls. The results are compatible with statistical preemption. They do not establish a unique cognitive mechanism.
- **Reliable meaning cues** improved appropriate selection. No domain met the full criterion for additional suppression. With nouns, scrambling number cues depressed regularization by encouraging singular responses.
- **Ordinary exposure** produced uncertain estimates. The intervals include zero and meaningful effects in both directions.
- **Scope** is limited by the comparative tokenizer, the failed verb transfer check, the small number of seeds and the exploratory sequence of designs. The final replay experiment ended below the 40% development threshold in all four conditions.

## Rebuild on CPU

Use Python 3.13 in a fresh virtual environment. From this directory run

```sh
python -m pip install -r requirements.txt
python analysis/reproduce.py
```

With the dependencies installed, reanalysis requires no network, raw text, pretrained model, GPU or checkpoint. Use `python analysis/reproduce.py --quick` for the core tables only. The full command checks input hashes, reconstructs results from scored records, checks 60 posterior summaries and regenerates both figures. A failed experimental threshold is an expected scientific result. A failed integrity check stops the program.

## Where to look

| Question | File |
| --- | --- |
| What changed for each item and seed? | [Paired contrasts](results/paired.csv) |
| What did the models generate? | [Production rates](results/rates.csv) and [criteria](results/criteria.csv) |
| Which noun responses changed? | [Transitions](results/noun_transitions.csv) and [selection](results/noun_selection.csv) |
| How sensitive are the intervals? | [Posterior estimates](results/posterior.csv) |
| How stable was verb transfer? | [Replay outcomes](results/delay.csv) and [seed differences](results/delay_seed.csv) |
| Which steps were planned locally? | [Training sources and local plans](training/) |

This is an anonymous research snapshot. The training archive documents the original GPU experiments. Reanalysis begins at exported scores. The training corpora and model weights are excluded. Corpus-specific terms and acquisition links are in the [guide](REPRODUCING.md). No license has been assigned to this draft.

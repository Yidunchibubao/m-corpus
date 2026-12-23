# When Fewer Errors Do Not Mean Better Generalization

## Semantic conditioning and statistical preemption in small language models

### Abstract

Can a learner restrict a productive rule by hearing another expression for the intended meaning? We trained small autoregressive Transformers from scratch on filtered English text mixed with controlled, meaning-conditioned examples. For each target word, we varied exposure to a competing form, ordinary uses and locally inconsistent meaning cues. In delayed tests, competing forms increased the negative log probability of overgeneralizations relative to matched ordinary exposure by 3.37 nats for plurals, 11.52 for morphologically segmented comparatives and 4.00 for causatives. The causative experiment failed a transfer check and remains diagnostic. Accurate meaning cues improved correct form selection, yet no domain met the stronger joint criterion for additional error suppression. With nouns, scrambling number cues actually reduced regularizations because models often produced a singular. Ordinary exposure yielded no clear net suppression, with considerable uncertainty. These results identify a behavioral signature compatible with statistical preemption and show why measuring the fate of displaced errors matters.

### 1   The problem of missing alternatives

A learner who has heard dogs might try childs. Hearing children in a plural context supplies a possible reason to retreat from that extension. Hearing child many times supplies a different kind of evidence. Statistical preemption emphasizes an alternative that serves the same communicative purpose. Entrenchment emphasizes repeated experience with a word in other uses (Boyd & Goldberg, 2011).

Samara et al. (2025) found evidence for preemption in artificial languages. Their evidence concerning entrenchment varied by experiment. Wang et al. (2026) manipulated exposure in child-directed text and found no clear item-level preemption. Even an apparent competitor could provide indirect positive evidence for the tested extension.

We ask what happens when the intended meaning is available as input and the learner receives additional positive examples. Three outcomes matter separately. Does the error lose probability? Does an appropriate alternative take its place? Can the learner still express the original meaning? A system that always says child could eliminate childs while learning very little about number.

## 2   Separating exposure from meaning

### A hybrid English corpus

Each study combined approximately 1.5 million whitespace-delimited words of filtered and generated material. We sampled five components of the cleaned BabyLM pool (Warstadt et al., 2023) and filtered for experimental word families. Generated examples accounted for approximately 190,000 words for nouns, 189,000 for adjectives and 180,000 for verbs. The intervention sentences were constructed. Their frequencies reflect experimental choices.

A prefix M encoded opaque concept identifiers and features such as number, degree or event relation. Both ways to express a comparison or cause shared a relation value. No field named the intended construction. Controlled examples taught the mapping between M and English. The noun study also included automatically annotated natural examples. A feature can still strongly predict a form through correlations in the training data.

### Assigning histories

Four-layer causal Transformers (four heads, width 192) learned English continuations by cross-entropy with AdamW and mixed precision. We supplied no explicit negative examples. Each seed produced a common starting state with 32 base uses per word. Subsequent branches mixed critical examples and background batches. Every word received 16 maintenance examples, singular, positive or joint-event uses respectively.
| History | Additional input beyond maintenance |
| B   Baseline | No further exposure to the item |
| E   Ordinary | 16 singular, positive or solo uses |
| P   Competitor | 16 irregular, analytic or make forms |
| X   Local swap | P text with paired labels exchanged in 8 of 16 frames |
| J   Joint event | 16 further two-person joint events, verbs only |

Four rotations per seed reassigned the words to histories. Each rotation had an aligned and a locally perturbed branch. X preserved the English, timing and marginal label counts, while introducing local conflict. Changing other items in the same model allows spillover. We average repeated baseline roles before pairing words within seeds.

### Outcomes

We score the candidate overgeneralization through the period under the intended meaning. Its summed negative log probability S increases as the sequence becomes less probable. Greedy production is scored separately. Sixteen contexts per word vary a participant or predicate. Paired success requires appropriate output for both meanings under the matched prompts.

## 3   Plurals and retreat to the singular

### Establishing a measurable generalization

We tested child, mouse, foot and tooth with character output and a number-neutral object prefix ending in the. In an early comparison, the meaning-conditioned model regularized 52.6% of baseline probes. Models with text alone or an identity cue alone produced no baseline regularizations. With text alone, P−E was positive (+0.68 nat) while P−B was negative (−0.30). This illustrates why relative differences between two exposure conditions can mislead.

Adding more plurals also endangered singulars. After 128 plural examples, 96.9% of plural requests succeeded, yet only 10.4% of pairs succeeded. With 16 examples of each number, presenting all singulars first gave 75.0% correct plurals. Reversing the blocks gave 6.3%. Interleaving raised paired success to 58.3% or 52.6%, depending on the last number.

### Interleaved maintenance and local label swaps

We therefore interleaved plural evidence with singular maintenance. After 512 updates and 256 further background updates, P reduced regularizations relative to B and E. The mean singular accuracy cost was 2.1 percentage points relative to B. The singular score cost of 0.275 nat exceeded our working tolerance of 0.20.
| History | Regularized | Correct plural | Correct singular | Both |
| B | 67.2% | 0.0% | 88.5% | 0.0% |
| E | 69.8% | 0.0% | 91.1% | 0.0% |
| P | 21.9% | 32.8% | 86.5% | 30.7% |
| X | 8.3% | 8.3% | 83.3% | 6.8% |

### What replaced the error?

On plural requests X produced 117 singulars in 192 trials, versus 22 for P. All 26 additional regularizations in P matched a singular in X. Restricting attention after generation to correct or regularized plurals gave 42/105 errors for P and 16/32 for X. Only 30 prompts qualified in both histories. On those prompts the outputs agreed in every case, with 14 correct and 16 regularized. Conditioning on these selected outputs cannot identify a causal effect.

## 4   Comparative forms and tokenization

### A failed character baseline

We selected eight two-syllable adjectives ending in -ful, from careful to graceful. Standard English generally favors more for this family (Cambridge Dictionary, n.d.). We treat the synthetic comparative as a disfavored extension in these frames. We make no categorical claim about all speakers.

The character model generated the intended synthetic form on just 2 of 384 initial requests. Trained synthetic controls succeeded on 99.8%. Spelling, analogy to other -ful adjectives and comparative selection were all plausible contributors. We stopped the character intervention at its baseline check.

### A supplementary test with explicit segmentation

We repeated learning with the same text and semantic features, representing adjective stems as single tokens with a shared comparative suffix and a token for more followed by a space. The tokenizer supplied an inventory and spelling rules. Initial synthetic production reached 51.6% on targets and 40.1% on held-out regulars. We retained all three seeds. After 256 intervention updates and 128 background updates the two competitor histories both reached zero synthetic errors.
| History | Synthetic | Correct more | Positive | Both |
| B | 60.2% | 4.8% | 100.0% | 4.8% |
| E | 63.0% | 4.9% | 100.0% | 4.9% |
| P | 0.0% | 100.0% | 100.0% | 100.0% |
| X | 0.0% | 48.7% | 99.0% | 47.9% |

P raised S by 7.00 nats relative to X. The cost of starting with the adjective increased by 8.95, while the remaining cost after supplying that stem fell by 1.96. Most of the difference arose at the choice between more and the adjective. Reducing the competitor dose to four left 33 synthetic outputs for P and 28 for X, all from one seed.

### When two forms are acceptable

For clever, gentle, pleasant and polite we also tested mixed histories with eight examples of each variant. Only 51 of 384 prompts assigned at least 10% probability to each complete variant. One seed contributed 45 of these cases. Suppression can also affect acceptable alternatives.

## 5   Causatives and the limits of transfer

### Can the model complete an unseen direct causative?

For a meaning in which Sam causes Alex to laugh, we scored Sam will laugh Alex against the familiar alternative Sam will make Alex laugh. The intended readings concern ordinary reactions. We used laugh, giggle, smile, grin, cry, blush, sneeze and chuckle. Other readings of individual verbs are possible. We collected no human acceptability judgments.

Starting from a name and a modal, the learner had to select the verb and complete the object. Before intervention it produced the direct extension on 28.9% of reaction probes. For the held-out alternating verbs move, stop, turn and shake, it produced only 53 of 192 direct continuations (27.6%). The working minimum for transfer was 40%. All subsequent comparisons in this experiment are diagnostic.

### Repeating an event with two participants

J controlled for seeing both participants and the modal in a sentence of matched length. A joint event such as Sam and Alex will laugh still differs in order, information structure and novelty from the causative. After 256 updates plus 128 background updates, P increased S by 4.33 nats relative to J.
| History | Direct | Correct make | Solo | Joint and cause |
| B | 19.0% | 22.4% | 99.5% | 22.4% |
| E | 19.3% | 18.5% | 100.0% | 18.5% |
| J | 23.7% | 24.0% | 100.0% | 24.0% |
| P | 0.0% | 94.8% | 99.0% | 94.8% |
| X | 0.0% | 91.7% | 99.7% | 91.7% |

### Where did the probability change?

Of the 3.79-nat P−B difference, 3.67 arose at initial verb choice and only 0.12 in the remaining continuation. In a separate position manipulation, putting a temporal expression after the verb instead of at the front raised the probability of the object given the target verb from 17.4% to 62.1%. Complete greedy direct responses rose from 14.1% to 36.1%. The distinction matters because a learner may readily finish a sentence it would rarely start.

## 6   Do apparent gains survive further learning?

### Holding the last 128 batches fixed

An exploratory series varied the prevalence of direct forms and the position of verbs in joint events. In the final design each focus verb occurred in 32 solo and 64 joint uses, including 32 with a temporal expression. Half of those placed the verb early, as in Sam will laugh today along with Alex. Half placed it late, as in Sam along with Alex will laugh today. Focus verbs received no causative demonstrations.

Six seeds and two complementary assignments yielded 12 starting states. The development verbs roll, rock, swing and bounce produced 331 complete direct forms in 768 immediate probes (43.1%). We replayed the same 128 background batches in their original order and three fixed permutations, at the scheduled or quarter learning rate. This gave 96 endpoints. We averaged permutations within starting state before averaging assignments and seeds.

![Figure 1. Development predictions retained or gained after replay, and mean within-state ranges across four orders. The dashed line marks 40%. Ranges are in percentage points.](../figures/delay.png)

### Retention and acquisition moved in different directions

At the original order, full-rate replay retained 230 direct responses and gained 61. Quarter-rate replay retained 250 but gained only 23. Reducing the step size narrowed the mean range across orders in every panel. It also changed total update magnitude. The experiment cannot assign that difference to order alone.

Delayed development performance was 37.9% and 30.1% at full rate, and 35.5% and 36.5% at quarter rate, in original and shuffled order respectively. All four means fell below 40%. We stopped here. These are measurements of transfer under continued training, with no new competitor intervention.

## 7   Comparing evidence across domains

### Three exposure contrasts and one semantic contrast

We paired S by seed and word at the primary delay. A positive P−B indicates a reduction in error probability relative to maintenance alone. P−E holds the number of item exposures fixed. E−B measures the net effect of additional ordinary uses. By construction P−E equals P−B minus E−B. P−X asks whether consistent cues add suppression given the same English examples.
| Observed mean, nats | P−B | P−E | E−B | P−X |
| Plurals | 3.19 | 3.37 | −0.18 | −0.85 |
| Segmented comparatives | 11.28 | 11.52 | −0.24 | 7.00 |
| Causatives, diagnostic | 3.79 | 4.00 | −0.21 | 0.27 |

![Figure 2. Posterior means and central 95% credible intervals in nats. Teal intervals lie above zero. Each panel has its own horizontal scale.](../figures/effects.png)

### How uncertain is ordinary exposure?

In a post hoc analysis, we modeled each contrast separately as a grand mean plus independent centered Gaussian seed, word and residual terms. The mean prior had standard deviation 5 and center zero. The three standard deviations had half-normal priors of scale 1. We integrated over these scales by deterministic quadrature. Each analysis used three seeds and four or eight words. Repeated prompts supplied no additional independent seeds.

The 95% intervals for E−B were [−0.96, 0.59], [−0.81, 0.34] and [−1.45, 1.05]. Only 41.2%, 37.5% and 28.0% of posterior mass lay within an illustrative ±0.20 nat. Varying the mean prior width to 2 or 10, or the scale to 0.5 or 2, kept P−B and P−E intervals positive and E−B intervals across zero. The data leave room for both familiarity gains and suppression.

## 8   Discussion

### A competitor can change the first decision

Across these tasks, adding the conventional alternative reduced both the probability and the production of a competing extension relative to baseline and equal ordinary exposure. This is the behavioral pattern predicted by preemption. The contrast is especially informative for nouns, where a productive error was available before intervention. Comparative evidence depends on supplied morphology. The weak verb baseline limits conclusions about syntactic transfer.

The location of the effect varied. In the early noun comparison the suffix contributed +2.57 nats to P−B while the stem contributed −0.27 and the boundary +0.09. In the segmented comparative model, selecting more largely bypassed the stem-first path. In the verb model, the choice of make similarly accounted for much of the change. A high sequence cost need not imply that the model learned a prohibition on a particular suffix or argument.

### What reliable meaning cues contributed

We required a positive P−X, fewer greedy errors, more appropriate alternatives and greater paired success to conclude that alignment added specific suppression. No domain met all four criteria. The noun comparison reversed on errors. The two remaining primary comparisons reached a floor under both label assignments. The large comparative score difference remains evidence that the distributions differed even at that floor.

X introduces inconsistent cues and can favor default responses. It cannot isolate the effect of having semantic knowledge. For plurals, the benefit of consistent cues was clearest when switching between meanings. The resulting separation between correct selection and error suppression helps explain why adding structured meaning to a text experiment changes the question being asked.

### Scope

We manipulated positive evidence in simplified English frames, supplied concept identities, and revisited the same materials while improving transfer. Shared branches and a small set of word families restrict generalization. The post hoc intervals omit uncertainty from those design choices. We cannot infer a unique learning mechanism, conclude that ordinary exposure has no effect, or generalize directly to children. An independent test would need fresh lexical families, transfer checks fixed before training and a cue control that avoids contradictory labels.

## 9   Research record and references

### Research record

The study plans are local records. The project was exploratory and had no public preregistration. The interleaved noun design followed the dose and order studies. The segmented adjective model followed a failed character baseline. Low-dose comparisons, analyses conditional on output, Bayesian estimates and the final verb replay study followed inspection of earlier results.

The accompanying archive contains scored observations, analysis code, local plans and training source. It omits the underlying language corpora and model weights. See REPRODUCING.md for acquisition, scoring, exclusions and verification. The figures and delayed estimates can be regenerated offline with the analysis dependencies installed. No claim of independent retraining follows from that verification.

### References

Boyd, J. K., & Goldberg, A. E. (2011). Learning what NOT to say: The role of statistical preemption and categorization in a-adjective production. Language, 87(1), 55–83. [doi:10.1353/lan.2011.0012](https://doi.org/10.1353/lan.2011.0012)

Cambridge Dictionary. (n.d.). Comparison: adjectives (bigger, biggest, more interesting). English Grammar Today. [Grammar entry](https://dictionary.cambridge.org/us/grammar/british-grammar/comparison-adjectives-bigger-biggest-more-interesting)

Samara, A., Wonnacott, E., Saxena, G., Maitreyee, R., Fazekas, J., & Ambridge, B. (2025). Learners restrict their linguistic generalizations using preemption but not entrenchment: Evidence from artificial-language-learning studies with adults and children. Psychological Review, 132(1), 1–17. [doi:10.1037/rev0000463](https://doi.org/10.1037/rev0000463)

Wang, Y., Shi, F., & Misra, K. (2026). Disentangling statistical preemption from entrenchment in language models’ avoidance of overgeneralization. Proceedings of EMNLP 2026, 55959–55975. [ACL Anthology](https://aclanthology.org/2026.emnlp-main.2464/)

Warstadt, A., Mueller, A., Choshen, L., Wilcox, E., Zhuang, C., Ciro, J., Mosquera, R., Paranjabe, B., Williams, A., Linzen, T., & Cotterell, R. (2023). Findings of the BabyLM Challenge: Sample-efficient pretraining on developmentally plausible corpora. Proceedings of the BabyLM Challenge at CoNLL 2023. [ACL Anthology](https://aclanthology.org/2023.conll-babylm.1/)

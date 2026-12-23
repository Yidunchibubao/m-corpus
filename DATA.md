# Reading the evidence

All CSVs are comma-separated with a header. Frequencies are proportions in [0,1] unless the column contains counts. S and cost fields are summed natural-log losses. A larger S means the model assigned lower probability to the tested extension. Blank fields can denote undefined conditional proportions. Every critical probability comparison uses the same candidate and prefix across histories.

## Provenance and granularity

[Source index](data/sources.csv) records the source path, original file SHA-256 and exported row count for 31 extracts. Some exports select columns, delays, frames or groups. Their bytes can differ from the original source. [Input hashes](inputs.sha256) cover the actual packaged CSVs and JSON, including the index and the numerical posterior reference. Raw English text, decoded strings, local checkpoints and optimized states are excluded.

| Files under data/ | Contents and analysis unit |
| --- | --- |
| noun.csv | Primary delayed neutral object results by seed, item and role. Repeated baseline roles have already been averaged. |
| noun_match.csv, noun_cross.csv | Paired P and X output categories for 192 requests, and cell-level log odds of switching number and preferring the legal plural to the error. Preserve row pairing within noun_match. |
| noun_early.csv, noun_parts.csv | Earlier model comparison and decomposition into stem, suffix and boundary contributions. |
| noun_dose.csv, noun_order.csv | Exposure counts and order experiments. Order data include an intermediate readout. The report uses dose 32. |
| adj_char.csv, adj_morph.csv, ful_inventory.csv | Character and segmented starting checks by seed and group, and an inventory of related background forms. |
| adj16.csv, adj4.csv | Delayed adjective cells for 16 and four additional uses. Target and acceptable-alternation words have different interpretations. |
| variants.csv, swap.csv | Per-context variant probabilities, production indicators and paired order checks. MixA and MixB pool 384 delayed contexts. |
| verb_origin.csv, verb.csv, verb_parts.csv | Initial transfer by word, delayed intervention by role, and initial verb vs remaining object costs. |
| verb_assignment.csv, verb_ratio.csv, verb_position.csv, verb_choice.csv, verb_migration.csv | Historical summaries for successive transfer designs. These tables use different sets of words and seeds. |
| conditional.csv | Historical post hoc P/X diagnostic summaries by seed and pooled. Noun counts are independently reconstructed from matched output categories. |
| delay_dev.csv, delay_immediate.csv | 96 endpoint development assessments and original decisions, including controls. |
| delay_trials.csv, delay_cells.csv | 24,576 scored delayed probes and 1,536 endpoint-by-word summaries. The join to immediate trials uses seed, rep, group, word and id. |
| delay_batches.csv, orders.json, dev_lock.json | Last 128 batches per seed, four zero-based permutations including identity, and original development artifact checksums. |
| delay_reproduction.csv, delay_match.csv, delay_first_check.csv, checks.json | State recovery, original-order comparisons, first-choice discrepancies and archived sequence score audit. |
| posterior_reference.csv | Historical numerical reference for validation only. The estimator receives the newly computed paired contrasts. |

## Condition labels

- In the intervention files B is maintenance only, E adds ordinary uses and P adds a conventional competing form. X has the same English as P with a local swap of meaning labels. BX and EX denote other items in the perturbed branches. Verb J adds joint uses. The main verb contrasts retain aligned controls and X.
- In the **separate replay experiment**, A and B indicate full-rate original and shuffled orders. C and D indicate quarter-rate original and shuffled orders. The rep column identifies a complementary corpus assignment. Repeated shuffles, assignments and prompts are dependent observations.
- AB combines two probe sets of eight contexts each. An uppercase P or X column in the noun transition data is the category selected under that history. In results/noun_transitions.csv rows are P and columns are X.

## Reading the outputs

- **rates.csv** uses error = regularized plural, synthetic target comparative or direct target causative. Alternative = irregular plural, analytic comparative or make causative. Base = singular, positive or solo accuracy. Pair = both appropriate responses in a matched meaning pair, joint and causative in the verb task. Error and alternative need not sum to one.
- **paired.csv** gives PB, PE, EB and PX as the first history's S minus the second's. **effects.csv** averages these within a study. **posterior.csv** contains observed differences, posterior means, equal-tail limits lo and hi, and probabilities above or within the specified thresholds. Default prior_mean_sd is 5 and prior_scale is 1. **integral_checks.csv** records grid and likelihood checks.
- **criteria.csv** separates retention from the four-way semantic test at delay. The descriptive retention limits are an accuracy decrease of at most 0.05 and an increase in legal base cost of at most 0.20 nat. A domain can fail preliminary checks independently.
- **delay.csv** reports initial and endpoint direct proportions. Kept, lost and gained use all probes as denominator. Retained is kept divided by initial. The field raw_V is a category-based first choice, p_V is the scored probability of starting with the verb, and p_finish conditions on that verb. Their product equals p_direct at trial level only.
- **delay_seed.csv** contrasts replay conditions within seed. **spread.csv** averages the maximum minus minimum across the four orders within a seed, assignment, panel and rate. **controls.csv** includes in-sample background loss.

These data support recomputing aggregate effects. They do not contain the full predictive distributions needed to redefine tokenization, modify a prompt or score new strings.

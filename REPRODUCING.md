# Reproducing the analyses and tracing the training runs

## 1. Verified path from scored records

The reference environment used Python 3.13.5, NumPy 2.1.3, pandas 2.2.3, SciPy 1.15.3 and Matplotlib 3.10.0. Use the root of this archive as your working directory. With a fresh Python 3.13 environment activated, run

```sh
python -m pip install -r requirements.txt
python analysis/reproduce.py
```

All subsequent computation is local. The script resolves paths relative to its own location. It creates results/ and figures/ if absent, and replaces generated files there. Run without Python optimization flags so the checks execute. When changing the analysis, keep an untouched copy of the input archive.

1. Check every file in inputs.sha256 and the dimensions recorded in data/sources.csv.
2. Reconstruct the delayed score contrasts within seed and word. Verify the identity PE = PB − EB and the three primary PB estimates. Recompute the decision criteria, noun transitions, dose and order checks, variant thresholds and replay summaries.
3. Match immediate decisions to delayed records and verify the 1,536 cells against all 24,576 scored trials. Test the original and shuffled endpoint means. The printed message about the failed development gate is expected.
4. Fit separate Gaussian crossed models to each paired effect using a balanced covariance decomposition. Verify the marginal likelihood against a dense calculation. Compare 48- and 72-point quadrature per scale, refining to 112 when the largest discrepancy exceeds 0.0001. See results/integral_checks.csv for the residual differences.
5. Compare all 60 posterior summaries against the archived reference with absolute tolerance 0.000001. Regenerate figures/effects.png and figures/delay.png. Font rendering may vary by platform.

The shorter command `python analysis/reproduce.py --quick` ends after step 3. The archival reference checks numerical agreement with an earlier implementation on these scores. It cannot independently validate the original text extraction or model training. The manuscript PDF is a fixed typeset copy of paper/Manuscript.md.

## 2. Crosswalk from paper to outputs

| Section | Relevant files under results/ unless otherwise noted |
| --- | --- |
| 3 | noun_early, noun_dose, noun_order, rates, criteria, noun_transitions, noun_selection, noun_cross |
| 4 | adj_char, adj_morph, adj16_rates, adj4_rates, adj_parts, variants, swap, data/conditional.csv |
| 5 | verb_origin, rates, verb_parts, data/verb_position.csv under pooled and target |
| 6 | delay, delay_seed, delay_orders, spread, controls |
| 7 | paired, effects, posterior, integral_checks |
| 8 | noun_parts, criteria, adj_parts, verb_parts |

Names in this table without extensions refer to CSV files. The primary comparisons are noun, adj16 and verb. The additional adj4 dose remains exploratory. The interval analyses use 12 noun or 24 adjective or verb seed-by-word cells. Correlated rotations and prompts are never counted as independent initializations.

## 3. Training archive and input acquisition

This section documents the historical path. A clean GPU retraining of the entire archive has not been verified for this release. Use an isolated copy because the scripts write intermediate corpora, logs and checkpoints next to the source. Some scripts resume completed runs, others check that specific folders are absent. Retain the directory hierarchy, UTF-8 text and original plan bytes. The local planning notes are in Chinese.

The runs used Python 3.10.19, PyTorch 2.7.1+cu118 with CUDA, an RTX 3060 Laptop GPU, spaCy 3.8.14 and en_core_web_sm 3.8.0. Several later training programs require CUDA fused AdamW and mixed precision. The CPU analysis pins are for a separate environment. Training also imports NumPy and analysis utilities use pandas and SciPy. The archive is a source record, without a frozen GPU environment.

- The source pool is the [Cambridge CLiMB clean/10M mirror](https://huggingface.co/datasets/cambridge-climb/BabyLM/tree/main/clean/10M). Consult the [dataset card and component terms](https://huggingface.co/datasets/cambridge-climb/BabyLM) and the [BabyLM challenge paper](https://aclanthology.org/2023.conll-babylm.1/) before obtaining or redistributing any text. Component-specific terms and citations apply. This archive supplies no corpus license.
- In training/phase0/raw/ place the five original files as aochildes.txt, cbt.txt, children_stories.txt, gutenberg.txt and simple_wikipedia.txt. Compare the file bytes against [training/sources.json](training/sources.json) before running extraction. A version or line-ending change can alter the hashes. Preserve the first line, which the historical reader skips.
- Place the unpacked English pipeline, including its config.cfg, in training/phase0/raw/english/en_core_web_sm/en_core_web_sm-3.8.0/. The extractor selects ASCII sentences, applies conservative substring exclusions and records source offsets. This can remove unrelated words containing a target string.
- The corpus is a hybrid. The natural background is filtered and sampled. Productive mappings and target histories are deliberately enriched with generated material. Corpus word counts describe input pools. Replaying a background batch contributes additional exposure.
- The early demo.py and audit.py prototype files are historical and are unnecessary for any paper result. The linguistic input for the actual studies is built by the phase and study programs below.

## 4. Historical entry points

Run each file in its own Python process, for example `python extract.py` from training/phase0. Filenames in a row are listed in dependency order. A flag or positional verb after a filename is a program argument. The later study3 subpaths are relative to training/study3. The table indexes the main training line and selected audits. Additional exploratory scripts depend on intermediate files from their own runs.

| Working folder | Main entry points |
| --- | --- |
| phase0 | extract.py → build.py. Optional pilot train.py --cap 32 --seeds 17 41 writes a replication directory. |
| phase1 | design.py → validate.py → experiment.py → analyze.py → errors.py → components.py. Seeds 131, 167, 211. U is an unseen-word diagnostic confined to this stage. |
| phase2 | common.py → dose.py → early.py → order.py → analysis.py. Seeds 307, 359, 419. Keep the aligned M origins for phase3. |
| phase3 | run.py → summarize.py → transitions.py → crossed.py → verify.py. Uses the same phase2 origins with 2,495 updates, then 512 intervention and 256 background updates. |
| study2 | materials.py → learn.py → baseline.py. The character baseline failed. The supplementary path uses morph.py → baseline.py → intervene.py → effects.py → verify.py. For low dose use low.py → effects.py --low → verify.py --low. Seeds 503, 547, 593. |
| study2/alternation | train.py → audit.py → analyze.py → train.py --swap → order.py → verify.py. The spelling audit check_inputs.py is separate. |
| study3 | materials.py → model.py → assess.py → intervene.py --diagnostic → analysis.py → decompose.py → verify.py. Seeds 631, 673, 727. The diagnostic flag records the initial failed transfer check. |
| study3 | transfer/experiment.py prepare train → transfer/evaluate_all.py. Separate bridge.py and bridge_report.py live in transfer/. |
| study3 | ratio/trial.py prepare → ratio/verify_input.py → ratio/trial.py train → ratio/gates.py |
| study3 | position/train_position.py prepare train → position/audit_position.py → position/measure.py → position/repeat_seeds.py → position/combine.py |
| study3 | choice/train.py prepare train → choice/checks.py --full → choice/score.py |
| study3 | variety/mixed.py prepare train → variety/evaluate.py. Keep both versions for seeds 1223, 1289, 1361, 1427, 1493, 1559. |
| study3 | delay/recover.py → delay/run.py run test → delay/immediate.py → delay/tokens_check.py → delay/summary.py. The earlier training-time source snapshot is delay/training_source.txt. |

The historical review utilities read local outputs from multiple stages. The portable estimator in analysis/bayes.py consumes the reconstructed paired table directly. The root requirements file covers this portable path only.

## 5. Known limits of the record

- The original comparative background contained 192 instances of the spelling *glader*. The spelling audit found identical segmented token sequences when retaining the original length buckets. It does not repair or validate the character experiment. The character baseline is reported as observed.
- Recovery reproduced the immediate model weights exactly for 10 of 12 states and both endpoints for 9. The original-order decision comparisons had zero changes. Floating-point details and full decoded strings can differ. These checks are historical records collected when the weights were available.
- The recorded replay score audit found a maximum absolute discrepancy of zero across 49,152 candidate scores. Eleven first-choice records required inspection. Nine involved a difference between the generated and separately scored first token and two involved output parsing. Full direct responses are counted from completed outputs. Keep the original decisions and probabilities separate.
- A variant threshold is a descriptive cutoff on the two absolute sequence probabilities, without renormalizing them to sum to one. The conditional error analysis selects outputs after the intervention. It cannot identify a causal effect within an invariant subset of trials.
- Local plans, exploratory redesigns and post hoc uncertainty analysis coexist in this record. The original failed checks remain part of the results.

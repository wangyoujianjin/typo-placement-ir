# Which Word Breaks Search?

A paired study of typo placement in lexical retrieval. One query produces two matched tests. One edit changes its most frequent eligible term, the other its least frequent. The experiment measures how much the choice of word affects retrieval and whether correcting the spelling recovers the ranking.

The [experiment plan](refine-logs/EXPERIMENT_PLAN.md) records the questions and controls. The source is a CPU implementation. It needs neither trained weights nor credentials.

## Main result

|Collection|Paired queries|BM25 common|BM25 rare|Paired gap, 95% bootstrap interval|
|---|---:|---:|---:|---:|
|SciFact|300|0.662|0.587|0.075 [0.048, 0.103]|
|NFCorpus|202|0.267|0.172|0.095 [0.063, 0.127]|
|SCIDOCS|999|0.147|0.116|0.031 [0.023, 0.038]|

All scores above use nDCG@10. Positive gaps mean that the rare-target edit costs more. Of 27,018 paired single-edit trials, 24,710 produced an out-of-vocabulary token. In every such case BM25 agreed with dropping the term on nDCG@10, Recall@100 and first relevant rank (capped at 101).

## Reproduce

Use Python 3.12.10 with a virtual environment. Commands below run from this directory. On macOS and Linux use `source .venv/bin/activate` for activation.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest -v
python experiment.py --datasets scifact --limit 6 --out smoke
python experiment.py
python verify_bm25.py --data data --check results
python verify_invariants.py
python analyze.py
python report.py
```

The full run downloads about 148 MB from the [BEIR dataset host](https://github.com/beir-cellar/beir/wiki/Datasets-available) into `data/` and verifies the original archives against the SHA-256 values in `experiment.py`. The source texts stay in those archives. Please follow each dataset's original license. To use existing ZIPs, pass their directory with `--data`. The experiment rewrites the three result CSVs. Use `--out rerun` and pass `--results rerun` to the analysis, report and invariant scripts and `--check rerun` to the independent validator to keep the reference results intact.

## Inspect the results without rerunning retrieval

Run `python verify_invariants.py`, `python analyze.py` and `python report.py` against the included scores. The last command creates LaTeX table rows and vector figures in `generated/`. The validator `verify_bm25.py` is independent of the retrieval implementation and needs the original ZIPs.

| File under results/ | Contents |
|---|---|
| scifact.csv, nfcorpus.csv, scidocs.csv | One record per query, condition, operation, seed and system |
| summary_cohorts.csv | Selection counts and clean gate activity |
| summary_scores.csv | Query-weighted means and between-seed standard deviations |
| summary_contrasts.csv | Paired nDCG differences, 95% intervals and win/tie/loss counts |
| summary_operations.csv, summary_seeds.csv | Disaggregated results |
| summary_diagnostics.csv | Target frequency, length, relevance overlap and restoration |
| summary_overlap.csv | Clean minus token removal by positive-document coverage |
| summary_restoration.csv | Rare-edit scores by collision and candidate status |
| summary_length.csv | Uniform edit losses on single-token and longer queries in the broad cohort |

## Design and interpretation

* The primary cohort requires two alphabetic, single-occurrence, in-vocabulary query terms of at least four letters with unequal document frequencies. Both must allow a nontrivial adjacent swap. The equal-length control maximizes the frequency ratio among length-matched pairs. The uniform condition samples from all editable token positions, allowing repetitions and out-of-vocabulary terms. It is reported on the matched cohort and on all queries with at least one editable token.
* Seeds 17, 29 and 43 fix the selected character for each operation, with independent deterministic random streams keyed by dataset and query ID. A swap exchanges unequal neighbors, deletion removes one character and replacement chooses a different lowercase letter uniformly. Draws can coincide. Each query has equal weight. Resample queries after averaging draws.
* BM25 uses positive smoothed IDF with k1=1.2 and b=0.75. Char is word-boundary trigram TF-IDF cosine. Fusion equally averages the two peak-normalized scores. Gate uses Fusion if any alphabetic token of at least three letters is absent from the collection. Unique and Freq apply one-edit correction to such tokens before BM25. Unique requires a single candidate. Freq uses the largest document frequency with lexicographic tie breaking.
* Only positive scores enter the ranking, with document IDs breaking exact ties. nDCG@10 uses linear relevance gains. Recall@100 counts all grades above zero equally. Unjudged documents score zero. No labels enter target selection, indexing, ranking or correction.
* In the contrast file, gap, eq_gap, original_on_equal and drop_gap are common minus rare. The loss rows are clean minus the named condition. The other rows give the specified system or condition difference. Bootstrap intervals are marginal percentile intervals, with 10,000 draws and seed 2026.

## Raw columns

`qid` is the BEIR query identifier. `condition` selects clean, uniform, common, rare or a BM25-only control (eq_ and drop_ prefixes). `rank` is the first positive rank, with 101 denoting no hit in the first 100. `matched`, `equal` and `broad` are eligibility flags. `qsize` counts original tokens. `gate` flags an eligible unknown term in the observed query. `df`, `length` and `covered` refer to the original target, with coverage indicating a match in any positively judged document. `collision` indicates that the edited form already exists in the collection. `candidates` counts considered dictionary repairs (zero on collisions). `restored` tests whether Freq recovered the edited token. Other unknown terms can also change. Empty fields are inapplicable.

This study measures controlled perturbations. It does not estimate natural user error rates. See [ARIS workflow notes](refine-logs/WORKFLOW.md) for the research process and source versions.

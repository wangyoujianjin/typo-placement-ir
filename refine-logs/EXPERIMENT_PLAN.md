# Experiment plan · 2026-12-13

ARIS experiment-plan, before running the retrieval comparisons. This is an internal plan, not a public preregistration.

## Claim map

|Question|Minimum evidence|Blocks|
|---|---|---|
|Does targeting the less frequent token hurt BM25 more, holding query and edit count fixed?|Positive mean paired nDCG difference (common minus rare), query bootstrap intervals, with failures retained.|1, 2, 4|
|Can character matching or lexicon repair recover lost relevance without sacrificing clean results?|Absolute performance on both clean and noisy inputs, paired against BM25, with simple correction controls.|3, 4|

An alternative explanation is that length and the chance of making a real word drive the difference. Also check whether the relevant documents even contain the rare token. No neural or deployment superiority claim.

## Blocks and run order

1. **M0–M1, required.** Check toy rankings, gains and candidate selection. Use the full test splits of BEIR SciFact, NFCorpus and SCIDOCS. Independently recompute clean BM25. Stop for inconsistencies. Profiles and clean baselines go in the paper.
2. **M2, required.** Within each query take the lowest and highest document frequency (DF) among single-occurrence alphabetic in-vocabulary terms of length at least four, requiring a strict gap. One adjacent swap of unequal characters, one deletion, or one substitution to another letter. Draw a position with seeds 17, 29, 43. Contrast common and rare under the same query, edit type and seed. Average within query before resampling 10,000 times. Include a separate uniform target on the wider population of queries with at least one editable term, allowing OOV. Report absolute nDCG@10 (linear gains) and Recall@100. An uncertain difference weakens the placement claim. Figure and full tables.
3. **M3, required.** Compare BM25 (1.2, 0.75), word-boundary character trigram TF-IDF, max-normalized half fusion, fusion only on an OOV of length at least three, and BM25 after unique-only or most-frequent one-edit OOV correction. No test tuning. Diagnose when simple correction fails and report any clean trade-off. Score every system on identical variants. Include all methods in tables.
4. **M4, required.** Check the BM25 placement gap on equal-length pairs and with token removal as a collision-free intervention. Separate by relevant-document token coverage for interpretation, never for ranking. NICE: show example rank changes, per-operation variation and query-level uncertainty for repair. Report null or reversed results.

## Budget and risks

Local CPU, zero GPU hours, approximately 150 MB compressed data. Estimate under 20 minutes for the main run. Cache sparse term scores. Do not distribute corpus texts. Synthetic errors allow controlled contrasts only. Expect short queries to drop out of matched tests. Show coverage and an additional broad population. Keep every query as the unit even when edits coincide. Validate qrels and tie order. No human evaluation.

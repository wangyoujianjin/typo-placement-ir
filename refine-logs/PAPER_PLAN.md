# Which Word Breaks Search?

Empirical diagnostic paper. CVPR 2026 LaTeX, course version. Core question: how does the location of a single typo change the measured robustness and relative ranking of lexical retrieval methods?

## Claims and evidence

|Claim under test|Evidence|Status at outline|Section|
|---|---|---|---|
|BM25 suffers more when a rare term is edited, on matched queries.|Paired gaps with query bootstrap and same-length controls.|Positive point estimates on SciFact and NFCorpus. Await full tests.|Experiments|
|Deleting the token predicts damage when an edit leaves the lexicon.|Algebra for additive scoring, paired removal runs and relevance-coverage split.|Analytic identity, verify every row.|Protocol and analysis|
|The best repair depends on where errors occur.|Six systems on clean, uniform, common and rare variants. Clean trade-offs, OOV collision and candidate ambiguity.|Open. Compare aggregate rank and CIs separately.|Results|

## Narrative and visuals

1. Abstract and opening. Give a concrete example and a paired comparison of single edits. Figure 1 shows BM25 query-level contrasts by collection, alongside token removal and equal-length pairs. Figure source: summary_contrasts. Report unsupported subgroups plainly.
2. Related work. Position against prior stress on high-IDF terms (Sidiropoulos and Kanoulas), query variation, word correction, character matching, robust dense models and OOV routing. No priority or dense retrieval claim.
3. Protocol. Define target terms, edit distribution, matched and broad cohorts, qrels, paired estimand, BM25 identity and the no-decrease condition. Table 1 covers BEIR test sets and cohort sizes.
4. Results. Full matched scores and recall, clean and broad results from summary_scores. Distinguish uniform placement on the same queries from broad coverage. Compare repair and fusion against clean counterparts and each other.
5. Diagnostic analysis. Characterize relevance overlap and recoverability with summary_diagnostics, overlap, restoration. Visualize a second contrast or useful stratification. Show a positive and a counterexample. Explicit synthetic-error limitations.
6. Conclusion and code / ARIS disclosure. References followed by detailed operation tables from summary_operations. Source package preserves generated tables, figures and compilation instructions.

## Outcome after review

All three primary BM25 gaps and all equal-length gaps are positive with pointwise 95% intervals above zero. The analysis uses a paired shift in Freq minus Fusion and keeps the common-target uncertainty explicit. A descriptive split by document overlap and the edit-level collision counts accompany the removal control. The study does not assert a statistically supported reversal of method rankings.

# Research workflow

This study used the Markdown skills from [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep/tree/ae2e4ae49d12ed8cce01f4927c43c7ade97271df) in a Codex session. The archived source revision was ae2e4ae49d12ed8cce01f4927c43c7ade97271df. The version of the [CVPR 2026 author kit](https://github.com/cvpr-org/author-kit/tree/12909ae437f6dbc7435069cfdb4ca44c18e6a02f) was CVPR2026-v1(latex).

| ARIS stage | What was done | Record |
|---|---|---|
| experiment-plan | Define competing explanations, cohorts and endpoints before running comparisons | EXPERIMENT_PLAN.md and EXPERIMENT_TRACKER.md |
| run-experiment | Local CPU smoke test followed by the original three ZIP archives and per-query records | experiment.py, test_experiment.py and results |
| analyze-results | Align queries and compare paired outcomes, controls and edit seeds | analyze.py and summary tables |
| paper-plan | Outline the paper and obtain a fresh Codex review of the claims, code and evaluation plan | PAPER_PLAN.md |
| paper-write and paper-compile | Use the official author kit for the English report, derive numerical tables and plots directly from measured results | report.py and local manuscript |

The ARIS reviewer route resolved to the native Codex backend. Reviews used separate Codex contexts within the same host. The session did not establish a different reviewer model family. ARIS was used as a set of research instructions, with local CPU scripts and Tectonic in place of remote execution and a standalone pdfLaTeX toolchain. No automatic review score constitutes peer review.

## Outline review and follow-up analyses

A fresh reviewer flagged a possible overclaim about which repair wins. On that advice, the analysis contrasts the paired difference (Freq minus Fusion) under rare and common targeting. It also compares the equal-length gap with the original gap on the same subset. Both are exploratory additions made after seeing results on the first two collections. The uniform condition includes repeats and OOV terms. The conditional analysis uses judgments only after retrieval. It cannot serve as a deployable selector.

## Artifact map

* `summary_scores.csv` provides the matched and broader scores.
* `summary_contrasts.csv` provides the placement and repair plots. The row named `length_shift` is equal-pair gap minus unrestricted gap among those same queries. The row named `rare_minus_common_margin` is the paired change in Freq minus Fusion.
* `summary_overlap.csv` and `summary_diagnostics.csv` provide the coverage table.
* `summary_operations.csv` and the seed standard deviations in `summary_scores.csv` provide the detailed results.
* The executable validators check complete coverage and compare against an independently coded clean word baseline.
* An exploratory query-length breakdown in `summary_length.csv` followed the observed NFCorpus difference between broad and paired evaluations. Its share statistic divides a subgroup's summed clean-minus-uniform change by the corresponding sum over the full broad set.

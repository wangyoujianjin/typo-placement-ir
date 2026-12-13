"""Tabulate query-weighted effects and uncertainty. Run after experiment.py."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiment import METHODS, SHA256


def contrast(x):
    """Resample whole queries. Reuse the same bootstrap draws for matched contrasts."""
    a = np.asarray(x, float)
    assert np.isfinite(a).all() and len(a) > 0
    rng = np.random.default_rng(2026)
    means = np.concatenate([rng.choice(a, (250, len(a))).mean(axis=1) for _ in range(40)])
    lo, hi = np.quantile(means, [.025, .975])
    return dict(n=len(a), mean=a.mean(), lo=lo, hi=hi,
                wins=(a > 1e-12).sum(), ties=(abs(a) <= 1e-12).sum(), losses=(a < -1e-12).sum())


def analyze(folder):
    tables = {k: [] for k in ("cohorts", "scores", "contrasts", "operations", "diagnostics",
                              "overlap", "seeds", "restoration", "length")}
    for name in SHA256:
        d = pd.read_csv(folder / (name + ".csv"), dtype={"qid": str}, float_precision="round_trip")
        def add(table, **row):
            tables[table].append(dict(dataset=name, **row))
        bm = d[d.method.eq("BM25")]
        clean = bm[bm.condition.eq("clean")].set_index("qid")
        assert not clean.index.duplicated().any()
        add("cohorts", total=len(clean), matched=clean.matched.sum(), equal=clean.equal.sum(),
            broad=clean.broad.sum(), clean_gate=clean.gate.mean(), median_length=clean.qsize.median())
        # Exploratory breakdown of uniform noise on the broad cohort.
        broad = d[(d.broad == 1) & d.condition.isin(["clean", "uniform"])]
        for method, rows in broad.groupby("method"):
            paired = rows.groupby(["qid", "qsize", "condition"]).ndcg.mean().unstack()
            one = paired.index.get_level_values("qsize") == 1
            overall_loss = (paired.clean - paired.uniform).sum()
            for label, part in [("one", paired[one]), ("multiple", paired[~one])]:
                if len(part):
                    loss = part.clean - part.uniform
                    add("length", method=method, tokens=label, n=len(loss),
                        clean=part.clean.mean(), uniform=part.uniform.mean(), loss=loss.mean(),
                        net_loss_share=loss.sum()/overall_loss if overall_loss else np.nan)
        areas = {"all": ["clean"], "broad": ["clean", "uniform"],
                 "matched": ["clean", "common", "rare", "uniform"]}
        for area, conds in areas.items():
            view = d if area == "all" else d[d[area].eq(1)]
            for cond in conds:
                subset = view[view.condition.eq(cond)]
                qmeans = subset.groupby(["qid", "method"])[["ndcg", "recall"]].mean()
                for method in METHODS:
                    a = qmeans.xs(method, level=1)
                    byseed = subset[subset.method.eq(method)].groupby("seed")[["ndcg", "recall"]].mean()
                    add("scores", cohort=area, condition=cond, method=method, n=len(a),
                        ndcg=a.ndcg.mean(), recall=a.recall.mean(),
                        sd_ndcg=byseed.ndcg.std(ddof=1) if len(byseed)>1 else 0,
                        sd_recall=byseed.recall.std(ddof=1) if len(byseed)>1 else 0)
                    for seed, r in byseed.iterrows():
                        add("seeds", cohort=area, condition=cond, method=method, seed=seed,
                            ndcg=r.ndcg, recall=r.recall)
                if area == "matched" or (cond == "uniform" and area == "broad") or area == "all":
                    vals = qmeans.ndcg.unstack()
                    for method in METHODS[1:]:
                        add("contrasts", test=area+"_"+cond, method=method,
                            reference="BM25", **contrast(vals[method]-vals.BM25))
                    add("contrasts", test=area+"_"+cond, method="Freq",
                        reference="Fusion", **contrast(vals.Freq-vals.Fusion))
        for prefix in ("", "eq_", "drop_"):
            tmp = d[d.condition.isin([prefix+"common", prefix+"rare"])]
            for method, m in tmp.groupby("method"):
                scores = m.groupby(["qid", "condition"]).ndcg.mean().unstack()
                add("contrasts", test=prefix+"gap", method=method, reference="rare",
                    **contrast(scores[prefix+"common"]-scores[prefix+"rare"]))
        for (cond, op, method), m in d[d.condition.isin(["common","rare","uniform"])].groupby(
                ["condition","operation","method"]):
            add("operations", condition=cond, operation=op, method=method,
                n=m.qid.nunique(), ndcg=m.ndcg.mean(), recall=m.recall.mean())
        pairs = bm[bm.condition.isin(["common", "rare"])]
        means = bm[bm.matched.eq(1)].groupby(["qid", "condition"]).ndcg.mean().unstack()
        eq = means.dropna(subset=["eq_common", "eq_rare"])
        add("contrasts", test="original_on_equal", method="BM25", reference="rare",
            **contrast(eq.common-eq.rare))
        add("contrasts", test="length_shift", method="BM25", reference="original_gap",
            **contrast((eq.eq_common-eq.eq_rare)-(eq.common-eq.rare)))
        # Exploratory paired interaction suggested in the outline review.
        arms = d[d.condition.isin(["rare", "common"])].groupby(
            ["qid", "condition", "method"]).ndcg.mean().unstack()
        margin = (arms.Freq - arms.Fusion).unstack()
        add("contrasts", test="rare_minus_common_margin", method="Freq", reference="Fusion",
            **contrast(margin.rare - margin.common))
        for cond in ["common", "rare", "uniform"]:
            add("contrasts", test="loss", method="BM25", reference=cond,
                **contrast(means.clean-means[cond]))
        for method in METHODS:
            sub = d[d.matched.eq(1) & d.method.eq(method)]
            m = sub.groupby(["qid", "condition"]).ndcg.mean().unstack()
            add("contrasts", test="uniform_minus_rare", method=method, reference="rare",
                **contrast(m.uniform-m.rare))
        for cond, m in pairs.groupby("condition"):
            add("diagnostics", condition=cond, median_df=m.df.median(), mean_length=m.length.mean(),
                covered=m.covered.mean(), collision=m.collision.mean(), unique=(m.candidates==1).mean(),
                restored=m.restored.mean(), gate=m.gate.mean())
        rare = d[d.condition.eq("rare")].copy()
        rare["group"] = np.select([rare.collision.eq(1), rare.candidates.eq(1), rare.restored.eq(1)],
                                  ["collision", "unique", "multiple_hit"], "multiple_miss")
        for group, m in rare.groupby("group"):
            perf = m.groupby("method").ndcg.mean()
            add("restoration", group=group, edits=len(m)//len(METHODS), queries=m.qid.nunique(),
                **dict(perf))
        for target in ("common", "rare"):
            scores = bm[bm.condition.eq("drop_"+target)].set_index("qid")
            delta = clean.ndcg.loc[scores.index] - scores.ndcg
            for flag in [0, 1]:
                x = delta[scores.covered.eq(flag)]
                if len(x):
                    add("overlap", condition=target, covered=flag, **contrast(x))
    for table, rows in tables.items():
        pd.DataFrame(rows).to_csv(folder / f"summary_{table}.csv", index=False,
                                  float_format="%.10f", lineterminator="\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    analyze(ap.parse_args().results)

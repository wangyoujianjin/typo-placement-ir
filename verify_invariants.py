"""Validate per-query coverage, routing and BM25 invariants in the full results."""

import argparse
import csv
from collections import Counter
from itertools import groupby, product
from pathlib import Path


# Counts independently obtained from the BEIR ZIP files by filtering test
# queries, then checking distinct document frequencies among eligible tokens.
# Each tuple gives (all, uniform, matched, equal-length).
EXPECTED = {
    "scifact": (300, 300, 300, 255),
    "nfcorpus": (323, 319, 202, 98),
    "scidocs": (1000, 1000, 999, 867),
}
METHODS = ("BM25", "Char", "Fusion", "Gate", "Unique", "Freq")
EDITS = ("swap", "delete", "replace")
SEEDS = ("17", "29", "43")


def expected_keys(broad, matched, equal):
    yield from product(["clean"], ["none"], ["0"], METHODS)
    if broad:
        yield from product(["uniform"], EDITS, SEEDS, METHODS)
    if matched:
        yield from product(["common", "rare"], EDITS, SEEDS, METHODS)
        yield from product(["drop_common", "drop_rare"], ["drop"], ["0"], ["BM25"])
    if equal:
        yield from product(["eq_common", "eq_rare"], EDITS, SEEDS, ["BM25"])


def key(row):
    return row["condition"], row["operation"], row["seed"], row["method"]


def scores(row):
    return float(row["ndcg"]), float(row["recall"]), int(row["rank"])


def eligibility(row):
    return int(row["broad"]), int(row["matched"]), int(row["equal"])


def check_query(group, counts):
    rows = {}
    flags = eligibility(group[0])
    broad, matched, equal = flags
    if not 0 <= equal <= matched <= broad <= 1:
        raise ValueError("Inconsistent eligibility")
    counts.update(dict(all=1, uniform=broad, matched=matched, equal=equal, rows=len(group)))
    for row in group:
        k = key(row)
        if k in rows or eligibility(row) != flags:
            raise ValueError(f"Duplicate or inconsistent row: {k}")
        ndcg, recall, rank = scores(row)
        if not (0 <= ndcg <= 1 + 1e-12 and 0 <= recall <= 1 and 1 <= rank <= 101):
            raise ValueError(f"Invalid scores: {k}")
        rows[k] = row
    expected = set(expected_keys(*flags))
    if expected != rows.keys():
        raise ValueError(f"Incorrect experimental coverage: {expected ^ rows.keys()}")

    clean = scores(rows["clean", "none", "0", "BM25"])
    for (condition, op, seed, method), row in rows.items():
        if method == "Gate":
            # Gate must exactly select one of the two corresponding rankings.
            flag = rows[condition, op, seed, "BM25"]["gate"]
            if row["gate"] != flag or flag not in ("0", "1"):
                raise ValueError("Inconsistent gate flag")
            source = "Fusion" if flag == "1" else "BM25"
            if scores(row) != scores(rows[condition, op, seed, source]):
                raise ValueError(f"Gate metrics disagree with {source}: {key(row)}")
            counts["routes"] += 1
        if method != "BM25":
            continue
        if condition in ("common", "rare"):
            if row["collision"] not in ("0", "1"):
                raise ValueError(f"Missing collision flag: {key(row)}")
            if row["collision"] == "0":
                # An OOV replacement contributes the zero vector to word BM25.
                dropped = rows["drop_" + condition, "drop", "0", "BM25"]
                if scores(row) != scores(dropped):
                    raise ValueError(f"Non-collision differs from token drop: {key(row)}")
                counts["noncollisions"] += 1
        if op == "drop":
            if row["covered"] not in ("0", "1"):
                raise ValueError(f"Missing coverage flag: {key(row)}")
            if row["covered"] == "0":
                # Positive documents keep their scores, all others can only lose.
                ndcg, recall, _ = scores(row)
                if ndcg + 1e-12 < clean[0] or recall + 1e-12 < clean[1]:
                    raise ValueError(f"Uncovered token drop hurts retrieval: {key(row)}")
                counts["uncovered"] += 1


def verify(path, expected):
    counts = Counter()
    seen = set()
    with path.open(encoding="utf-8", newline="") as f:
        for qid, group in groupby(csv.DictReader(f), key=lambda row: row["qid"]):
            if qid in seen:
                raise ValueError(f"{path}: repeated query group {qid}")
            seen.add(qid)
            try:
                check_query(list(group), counts)
            except ValueError as error:
                raise ValueError(f"{path}, query {qid}: {error}") from error
    observed = tuple(counts[k] for k in ("all", "uniform", "matched", "equal"))
    if observed != expected:
        raise ValueError(f"{path}: expected {expected}, found {observed}")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    totals = Counter()
    for name, expected in EXPECTED.items():
        counts = verify(args.results / f"{name}.csv", expected)
        totals.update(counts)
        print(name, dict(counts))
    print("All checks passed", dict(totals))


if __name__ == "__main__":
    main()

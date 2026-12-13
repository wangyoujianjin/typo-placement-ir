"""Recompute clean BM25 directly from BEIR ZIPs, independently of experiment.py.

Example: python verify_bm25.py --data data --check results
"""

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def evaluate(zip_path):
    name = zip_path.stem
    relevance = defaultdict(dict)
    with ZipFile(zip_path) as archive:
        with archive.open(f"{name}/qrels/test.tsv") as f:
            next(f)
            for line in f:
                qid, doc_id, grade = line.decode().split()
                if int(grade) > 0:
                    relevance[qid][doc_id] = int(grade)
        with archive.open(f"{name}/queries.jsonl") as f:
            queries = {
                q["_id"]: tokens(q["text"])
                for q in map(json.loads, f)
                if q["_id"] in relevance
            }
        if queries.keys() != relevance.keys():
            raise ValueError("Missing test queries")

        # Keep only query-term postings. Length normalization still uses all tokens.
        postings = {word: [] for q in queries.values() for word in q}
        lengths = {}
        with archive.open(f"{name}/corpus.jsonl") as f:
            for doc in map(json.loads, f):
                doc_id = doc["_id"]
                words = tokens(doc["title"] + " " + doc["text"])
                lengths[doc_id] = len(words)
                for term, freq in Counter(words).items():
                    if term in postings:
                        postings[term].append((doc_id, freq))

    ids = sorted(lengths)
    positions = {doc_id: i for i, doc_id in enumerate(ids)}
    n = len(ids)
    k1, b = 1.2, 0.75
    avg_length = sum(lengths.values()) / n
    norm = {i: k1 * (1 - b + b * length / avg_length) for i, length in lengths.items()}
    weights = {}
    for term, documents in postings.items():
        df = len(documents)
        idf = math.log1p((n - df + 0.5) / (df + 0.5))
        weights[term] = [
            (positions[i], idf * (k1 + 1) * freq / (freq + norm[i]))
            for i, freq in documents
        ]
    result = {}

    def dcg(grades):
        return sum(g / math.log2(rank + 1) for rank, g in enumerate(grades[:10], 1))

    for qid, query in queries.items():
        scores = np.zeros(n)
        for word in query:
            for pos, weight in weights[word]:
                scores[pos] += weight
        # A stable full sort retains lexicographic document order on exact ties.
        order = np.argsort(-scores, kind="stable")[:100]
        rel = relevance[qid]
        gains = [rel.get(ids[i], 0) for i in order if scores[i] > 0]
        ndcg = dcg(gains) / dcg(sorted(rel.values(), reverse=True))
        recall = sum(g > 0 for g in gains) / len(rel)
        result[qid] = (ndcg, recall)
    return result


def compare(csv_path, expected):
    actual = {}
    with csv_path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["condition"] == "clean" and row["method"] == "BM25":
                qid = row["qid"]
                if qid in actual:
                    raise ValueError(f"Duplicate clean BM25 row for {qid}")
                actual[qid] = float(row["ndcg"]), float(row["recall"])
    if actual.keys() != expected.keys():
        raise ValueError(f"Query ID mismatch in {csv_path}: {actual.keys() ^ expected.keys()}")
    for qid, target in expected.items():
        if not np.allclose(actual[qid], target, rtol=0, atol=1e-8):
            raise ValueError(f"{csv_path}, {qid}: found {actual[qid]}, expected {target}")
    print(f"  Matched all {len(expected)} queries to absolute tolerance 1e-8.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"), help="BEIR ZIP directory")
    parser.add_argument("--check", type=Path, help="Compare against per-query result CSVs")
    args = parser.parse_args()
    for name in ("scifact", "nfcorpus", "scidocs"):
        results = evaluate(args.data / f"{name}.zip")
        ndcg, recall = np.mean(list(results.values()), axis=0)
        print(f"{name} ({len(results)} queries): nDCG@10={ndcg:.10f} Recall@100={recall:.10f}")
        if args.check is not None:
            compare(args.check / f"{name}.csv", results)


if __name__ == "__main__":
    main()

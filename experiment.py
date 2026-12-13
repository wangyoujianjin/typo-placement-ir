"""Paired single-edit retrieval experiments. No model fitting on queries or qrels."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import random
import re
import string
import time
from zipfile import ZipFile

import numpy as np
import requests
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

SHA256 = {
    "scifact": "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165",
    "nfcorpus": "efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b",
    "scidocs": "96640201687767c9b1fcc5af7a80b90fb325b37fa25329c2586c25edcfa17ef1",
}
SEEDS = (17, 29, 43)
EDITS = ("swap", "delete", "replace")
METHODS = ("BM25", "Char", "Fusion", "Gate", "Unique", "Freq")
WORDS = re.compile("[a-z0-9]+")
LETTERS = string.ascii_lowercase


def load(data, name):
    data.mkdir(exist_ok=True, parents=True)
    path = data / (name + ".zip")
    if not path.exists():
        root = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/"
        with requests.get(root + path.name, stream=True, timeout=120) as r:
            r.raise_for_status()
            with path.with_suffix(".part").open("wb") as fp:
                for chunk in r.iter_content(2**20):
                    fp.write(chunk)
        path.with_suffix(".part").replace(path)
    with path.open("rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != SHA256[name]:
            raise ValueError(f"Unexpected data for {name}. Inspect {path} before retrying.")
    with ZipFile(path) as z:
        def read(file):
            with z.open(name + "/" + file + ".jsonl") as fp:
                yield from map(json.loads, fp)
        docs = {d["_id"]: d["title"] + " " + d["text"] for d in read("corpus")}
        ids = sorted(docs)
        docno = {d: i for i, d in enumerate(ids)}
        labels = defaultdict(dict)
        with z.open(name + "/qrels/test.tsv") as fp:
            next(fp)
            for row in fp:
                q, d, s = row.decode().strip().split("\t")
                if int(s) > 0:
                    labels[q][docno[d]] = int(s)
        queries = {q["_id"]: WORDS.findall(q["text"].lower()) for q in read("queries")
                   if q["_id"] in labels}
        assert labels.keys() == queries.keys() and not set(ids).intersection(queries)
    return [docs[i] for i in ids], queries, labels


def editable(w):
    return len(w) >= 4 and w.isalpha() and len(set(w)) > 1


def targets(words, df, equal=False):
    """Return (common, rare) positions. Ties within a DF extreme go to the first."""
    cnt = Counter(words)
    eligible = [i for i, w in enumerate(words) if editable(w) and cnt[w] == 1 and w in df]
    pairs = [(i, j) for i in eligible for j in eligible if df[words[i]] > df[words[j]]
             and (not equal or len(words[i]) == len(words[j]))]
    if pairs:
        return max(pairs, key=lambda p: df[words[p[0]]] / df[words[p[1]]])
    return None


def edit(word, kind, rng):
    if kind == "swap":
        k = rng.choice([i for i in range(len(word)-1) if word[i] != word[i+1]])
        return word[:k] + word[k:k+2][::-1] + word[k+2:]
    k = rng.randrange(len(word))
    c = "" if kind == "delete" else rng.choice(LETTERS.replace(word[k], ""))
    return word[:k] + c + word[k+1:]


def variants(w):
    """All distance-one deletions, transpositions, substitutions and insertions."""
    for k in range(len(w)+1):
        a, b = w[:k], w[k:]
        if b:
            yield a + b[1:]
            if len(b) >= 2:
                yield a + b[1] + b[0] + b[2:]
        for c in LETTERS:
            yield a + c + b
            if b:
                yield a + c + b[1:]


def metrics(scores, rel):
    # Stable ties by document ID. Never pad a short result with zero-score hits.
    ix = np.flatnonzero(scores > 0)
    rank = ix[np.argsort(-scores[ix], kind="stable")[:100]]
    def dcg(gains):
        return sum(g / np.log2(k+2) for k, g in enumerate(gains))
    ndcg = dcg([rel.get(i, 0) for i in rank[:10]]) / dcg(sorted(rel.values(), reverse=True)[:10])
    hits = [k for k, i in enumerate(rank, 1) if i in rel]
    return float(ndcg), len(hits) / len(rel), min(hits, default=101)


def normalized(x):
    peak = x.max()
    return x / peak if peak else x


class Index:
    def __init__(self, docs):
        word = CountVectorizer(token_pattern=r"[a-z0-9]+", dtype=np.float64)
        tf = word.fit_transform(docs)
        length = tf.sum(axis=1).A1
        self.n, self.vocab = tf.shape
        self.lookup = word.vocabulary_
        self.bm = tf.T.tocsr()
        dfs = np.diff(self.bm.indptr)
        self.df = {w: int(dfs[i]) for w, i in self.lookup.items()}
        idf = np.log1p((self.n - dfs + .5) / (dfs + .5))
        k = 1.2 * (.25 + .75 * length / length.mean())
        freq = self.bm.data
        freq[:] = 2.2 * freq / (freq + k[self.bm.indices]) * np.repeat(idf, dfs)
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), lowercase=False)
        clean = (" ".join(WORDS.findall(d.lower())) for d in docs)
        self.char = self.vec.fit_transform(clean).T.tocsr()
        # Clear between datasets to release bound method references and matrices.
        self.candidates = lru_cache(maxsize=50000)(self._candidates)

    def _candidates(self, w):
        return sorted(set(v for v in variants(w) if v in self.df),
                      key=lambda v: (-self.df[v], v))

    def unknown(self, w):
        return len(w) >= 3 and w.isalpha() and w not in self.df

    def postings(self, w):
        i = self.lookup[w]
        a, b = self.bm.indptr[i:i+2]
        return self.bm.indices[a:b], self.bm.data[a:b]

    def bm25(self, words):
        scores = np.zeros(self.n)
        for w in words:
            if w in self.lookup:
                ids, values = self.postings(w)
                scores[ids] += values
        return scores

    def systems(self, words):
        bm = self.bm25(words)
        vec = self.vec.transform([" ".join(words)])
        ch = np.zeros(self.n)
        for i, weight in zip(vec.indices, vec.data):
            a, b = self.char.indptr[i:i+2]
            ch[self.char.indices[a:b]] += weight * self.char.data[a:b]
        fuse = .5 * (normalized(bm) + normalized(ch))
        oov = {w: self.candidates(w) for w in words if self.unknown(w)}
        result = dict(BM25=bm, Char=ch, Fusion=fuse, Gate=fuse if oov else bm)
        for name in ("Unique", "Freq"):
            repaired = [oov[w][0] if oov.get(w) and (name == "Freq" or len(oov[w]) == 1)
                        else w for w in words]
            result[name] = self.bm25(repaired) if repaired != words else bm
        return result


def rng_for(*parts):
    return random.Random("|".join(map(str, parts)))


def run(name, data, out, limit=None):
    start = time.monotonic()
    docs, queries, labels = load(data, name)
    idx = Index(docs)
    print(name, len(docs), "docs", len(queries), "queries", idx.vocab, "terms", flush=True)
    fields = ("qid condition operation seed method ndcg recall rank matched equal broad "
              "qsize gate df length covered collision candidates restored").split()
    out.mkdir(exist_ok=True, parents=True)
    with (out / f"{name}.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(fields)
        for qno, q in enumerate(sorted(queries)[:limit]):
            original = queries[q]
            rel = labels[q]
            pair = targets(original, idx.df)
            equal = targets(original, idx.df, True)
            broad = [i for i, w in enumerate(original) if editable(w)]

            def record(condition, op="none", seed=0, pos=None, only_bm=False):
                words = original.copy()
                df = length = covered = collision = candidates = restored = ""
                if pos is not None:
                    w = words[pos]
                    df, length = idx.df.get(w, 0), len(w)
                    covered = int(df > 0 and any(i in rel for i in idx.postings(w)[0]))
                    if op == "drop":
                        words.pop(pos)
                    else:
                        noisy = edit(w, op, rng_for(name, q, op, seed))
                        words[pos] = noisy
                        collision = int(noisy in idx.df)
                        cand = [] if collision else idx.candidates(noisy)
                        candidates = len(cand)
                        restored = int(bool(cand) and cand[0] == w)
                gate = int(any(idx.unknown(w) for w in words))
                systems = {"BM25": idx.bm25(words)} if only_bm else idx.systems(words)
                for method, scores in systems.items():
                    writer.writerow([q, condition, op, seed, method, *metrics(scores, rel),
                                     int(bool(pair)), int(bool(equal)), int(bool(broad)),
                                     len(original), gate, df, length, covered, collision,
                                     candidates, restored])

            record("clean")
            for seed in SEEDS:
                if broad:
                    pos = rng_for(name, q, "target", seed).choice(broad)
                    for op in EDITS:
                        record("uniform", op, seed, pos)
                if pair:
                    for condition, pos in zip(("common", "rare"), pair):
                        for op in EDITS:
                            record(condition, op, seed, pos)
                if equal:
                    for condition, pos in zip(("eq_common", "eq_rare"), equal):
                        for op in EDITS:
                            record(condition, op, seed, pos, only_bm=True)
            if pair:
                for condition, pos in zip(("drop_common", "drop_rare"), pair):
                    record(condition, "drop", 0, pos, only_bm=True)
            if (qno+1) % 100 == 0:
                print(name, qno+1, "queries", round(time.monotonic()-start, 1), "s", flush=True)
    print(name, "done in", round(time.monotonic()-start, 1), "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--datasets", nargs="+", choices=SHA256, default=list(SHA256))
    parser.add_argument("--limit", type=int, help="smoke test, use a separate output directory")
    args = parser.parse_args()
    if args.limit and args.out == Path("results"):
        parser.error("set --out smoke for a limited run")
    for dataset in args.datasets:
        run(dataset, args.data, args.out, args.limit)

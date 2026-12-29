"""Selective classification for an English intent routing simulation."""

from collections import Counter, defaultdict
import csv
import json
import re
from time import perf_counter

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC

from .metrics import SEED, route_cut, route_stats


def canonical(text):
    return re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()


def clean(train, test):
    """The locked test stays intact. Only its normalized input keys are used here."""
    blocked = {canonical(t) for t, _ in test}
    grouped = defaultdict(list)
    for t, label in train:
        grouped[canonical(t)].append((t, label))
    kept, removed = [], Counter()
    for key, group in grouped.items():
        if not key or key in blocked:
            removed["overlap_rows"] += len(group)
        elif len({label for _, label in group}) != 1:
            removed["conflict_rows"] += len(group)
        else:
            kept.append(group[0])
            removed["duplicate_rows"] += len(group) - 1
    stats = dict(
        raw_train=len(train),
        raw_test=len(test),
        test_unique=len(blocked),
        overlap_keys=len(blocked & grouped.keys()),
        **removed,
    )
    return kept, stats


def load(paths):
    def parse(name):
        with paths[name].open(encoding="utf-8", newline="") as f:
            return [(row["text"], row["category"]) for row in csv.DictReader(f)]

    raw, test = parse("train.csv"), parse("test.csv")
    labels = sorted(json.loads(paths["categories.json"].read_text(encoding="utf-8")))
    if len(raw) != 10003 or len(test) != 3080 or len(labels) != 77:
        raise ValueError("BANKING77 schema or row count changed")
    pool, audit = clean(raw, test)
    train, val = train_test_split(
        pool, test_size=0.2, random_state=SEED, stratify=[label for _, label in pool]
    )
    splits = (train, val, test)
    keys = [{canonical(text) for text, _ in part} for part in splits]
    if sum(map(len, keys)) != len(set.union(*keys)):
        raise ValueError("Text leaked across splits")
    if any(set(y for _, y in part) != set(labels) for part in splits):
        raise ValueError("Missing label")
    audit.update(train=len(train), validation=len(val), test=len(test), classes=len(labels))
    return [list(zip(*part)) for part in splits], audit, np.array(labels)


def readout(scores, labels):
    order = np.argsort(-scores, axis=1, kind="stable")[:, :2]
    first, second = order.T
    top = np.take_along_axis(scores, order, axis=1)
    return labels[first], labels[second], top[:, 0] - top[:, 1]


def breakdown(gold, pred, auto):
    errors = Counter(
        zip(gold[(gold != pred) & auto].tolist(), pred[(gold != pred) & auto].tolist())
    )
    return [dict(actual=x, predicted=y, count=count) for (x, y), count in errors.most_common(6)]


def train(paths, out):
    start = perf_counter()
    ((train_text, train_y), (val_text, val_y), (test_text, test_y)), audit, labels = load(paths)
    train_y, val_y, test_y = map(np.array, (train_y, val_y, test_y))
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=30000
    )
    w = word.fit_transform(train_text)
    c = char.fit_transform(train_text)
    centers = normalize(np.vstack([np.asarray(w[train_y == k].mean(axis=0)) for k in labels]))
    model = LinearSVC(C=1, dual=True, max_iter=4000, random_state=SEED)
    model.fit(hstack((w, c), format="csr"), train_y)
    if not np.array_equal(model.classes_, labels) or model.n_iter_ >= model.max_iter:
        raise ValueError("SVM labels or convergence check failed")

    def predict(texts):
        words = word.transform(texts)
        both = hstack((words, char.transform(texts)), format="csr")
        return dict(
            centroid=readout(words @ centers.T, labels),
            svm=readout(model.decision_function(both), labels),
        )

    valid = predict(val_text)
    cuts = {k: route_cut(pred == val_y, margin) for k, (pred, _, margin) in valid.items()}
    locked = predict(test_text)
    results = {}
    with (out / "routing_scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["split", "model", "id", "actual", "predicted", "runner_up", "margin"])
        for name, cut in cuts.items():
            result = dict(cutoff=cut)
            for split, subset, gold in (("validation", valid, val_y), ("test", locked, test_y)):
                pred, second, margin = subset[name]
                result[split] = route_stats(pred == gold, margin, cut)
                result[split]["macro_f1"] = round(float(f1_score(gold, pred, average="macro")), 6)
                writer.writerows(
                    (split, name, i, y, p, s, float(m))
                    for i, (y, p, s, m) in enumerate(zip(gold, pred, second, margin))
                )
            result["confusions"] = breakdown(test_y, pred, margin >= cut)
            results[name] = result
    pred, _, margin = locked["svm"]
    with (out / "queues.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["queue", "actual", "auto_routed_here", "correct_auto", "review_from_queue"]
        )
        for k in labels:
            auto = margin >= cuts["svm"]
            writer.writerow(
                [
                    k,
                    sum(test_y == k),
                    sum(auto & (pred == k)),
                    sum(auto & (pred == k) & (test_y == k)),
                    sum(~auto & (test_y == k)),
                ]
            )
    return dict(
        seed=SEED,
        device="cpu",
        audit=audit,
        features=dict(word=w.shape[1], char=c.shape[1]),
        elapsed_seconds=round(perf_counter() - start, 2),
        models=results,
    )

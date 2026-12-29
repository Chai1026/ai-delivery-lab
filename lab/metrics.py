"""Pre-declared rules. All acceptance cutoffs are chosen on validation data only."""

from math import sqrt

import numpy as np

SEED = 20261229
MIN_PRECISION = 0.95
MIN_COVERAGE = 0.30
MAX_ESCAPE = 0.05
MIN_RECALL = 0.70
DEFECTS = ("substitute", "damage", "color")
CASES = ("valid", *DEFECTS)


def wilson95(success, total):
    """Descriptive two-sided Wilson interval for one binomial proportion."""
    if total == 0:
        return None
    z = 1.959963984540054
    p = success / total
    denom = 1 + z * z / total
    mid = (p + z * z / (2 * total)) / denom
    radius = z / denom * sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return [round(max(0.0, mid - radius), 6), round(min(1.0, mid + radius), 6)]


def ratio(count, total):
    return round(count / total, 6) if total else None


def route_stats(correct, margin, cutoff):
    auto = margin >= cutoff
    n, a, ok = len(correct), int(auto.sum()), int((auto & correct).sum())
    return dict(
        total=n,
        correct=int(correct.sum()),
        accuracy=ratio(int(correct.sum()), n),
        automatic=a,
        mistakes=a - ok,
        review=n - a,
        coverage=ratio(a, n),
        precision=ratio(ok, a),
        interval=wilson95(ok, a),
        pass_gate=bool(a and ok / a >= MIN_PRECISION and a / n >= MIN_COVERAGE),
    )


def route_cut(correct, margin):
    """Maximize volume subject to precision. Never split a tied score."""
    if not len(margin) or not np.isfinite(margin).all():
        raise ValueError("No finite validation scores")
    order = np.argsort(-margin, kind="stable")
    end = np.r_[margin[order][1:] != margin[order][:-1], True]
    eligible = end & (np.cumsum(correct[order]) >= MIN_PRECISION * np.arange(1, len(order) + 1))
    idx = np.flatnonzero(eligible)
    return float(margin[order[idx[-1]]]) if len(idx) else float(np.nextafter(margin.max(), np.inf))


def image_stats(scores, cutoff):
    by_case = {}
    for name in CASES:
        n = len(scores[name])
        a = int(np.sum(scores[name] >= cutoff))
        by_case[name] = dict(total=n, accepted=a, rate=ratio(a, n), interval=wilson95(a, n))
    gate = by_case["valid"]["accepted"] >= MIN_RECALL * by_case["valid"]["total"] and all(
        by_case[k]["accepted"] <= MAX_ESCAPE * by_case[k]["total"] for k in DEFECTS
    )
    return dict(cases=by_case, pass_gate=bool(gate))


def image_cut(scores):
    """Lowest nonnegative cutoff satisfying each defect cap. -1 denotes a hard veto."""
    cut = 0.0
    for name in DEFECTS:
        a = np.asarray(scores[name], dtype=float)
        if len(a) == 0 or not np.isfinite(a).all():
            raise ValueError("No finite validation scores")
        idx = len(a) - 1 - int(MAX_ESCAPE * len(a))
        cut = max(cut, float(np.nextafter(np.partition(a, idx)[idx], np.inf)))
    return cut

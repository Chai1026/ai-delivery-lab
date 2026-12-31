"""Reproducible run metadata and next-token accounting. Model-independent utilities."""

from hashlib import sha256
from pathlib import Path

from .task import SEED

ROOT = Path(__file__).resolve().parents[1]
N_TRAIN = 2048
N_TEST = 128
RANK = 8
ALPHA = 16
MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
LR = 0.00012
EFFECTIVE_BATCH = 8
MICROBATCH = 4
SOURCE = (
    "requirements.txt",
    "fiction/requirements.txt",
    "fiction/books.json",
    "fiction/__init__.py",
    "fiction/task.py",
    "fiction/corpus.py",
    "fiction/protocol.py",
    "fiction/model.py",
    "fiction/train.py",
    "bidkit/__init__.py",
    "bidkit/config.py",
    "bidkit/models.py",
    "bidkit/train.py",
    "bidkit/simulate.py",
    "bidkit/domain.py",
    "bidkit/protocol.py",
)


def source_hash(paths=SOURCE):
    h = sha256()
    for name in sorted(paths):
        h.update(name.encode() + b"\0" + (ROOT / name).read_bytes() + b"\0")
    return h.hexdigest()


def schedule(pairs, batch=EFFECTIVE_BATCH, seed=SEED):
    """Randomize each window, group by length for padding, then shuffle batches."""
    from random import Random

    if not pairs or len(pairs) % batch:
        raise ValueError("complete update batches required")
    rng = Random(seed)
    indices = list(range(len(pairs)))
    rng.shuffle(indices)
    batches = []
    for start in range(0, len(indices), batch * 16):
        window = indices[start : start + batch * 16]
        window.sort(key=lambda i: sum(map(len, pairs[i])))
        for i in range(0, len(window), batch):
            item = window[i : i + batch]
            rng.shuffle(item)
            batches.append(item)
    rng.shuffle(batches)
    return batches


def batch_rows(pairs, pad):
    """Right-pad, supervising the next token only. The final prompt position predicts answer[0]."""
    if not pairs or any(not p or not a for p, a in pairs):
        raise ValueError("empty token sequence")
    width = max(len(p) + len(a) for p, a in pairs)
    ids, mask, labels = [], [], []
    for prompt, answer in pairs:
        missing = width - len(prompt) - len(answer)
        ids.append(prompt + answer + [pad] * missing)
        mask.append([1] * (width - missing) + [0] * missing)
        labels.append([-100] * (len(prompt) - 1) + answer + [-100] * (missing + 1))
    return ids, mask, labels


def prose_mask(tok, scene, enc):
    """Withhold the supplied dialogue and EOS from a secondary held-out loss."""
    target = scene.target
    phrase = "“" + scene.line + "”"
    start = target.index(phrase)
    end = start + len(phrase)
    mapped = tok(target, add_special_tokens=False, return_offsets_mapping=True)
    if mapped["input_ids"] != enc[1][:-1]:
        raise ValueError("token alignment mismatch")
    out = [b <= start or a >= end for a, b in mapped["offset_mapping"]] + [False]
    if not any(out) or all(out[:-1]):
        raise ValueError("invalid dialogue mask")
    return out

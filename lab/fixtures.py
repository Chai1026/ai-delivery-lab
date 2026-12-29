"""Controlled product edits on Fashion-MNIST. No generative model or client photos."""

import gzip
from hashlib import sha256
import struct

import numpy as np

from .metrics import CASES, SEED

PALETTE = np.array(
    [[160, 211, 246], [250, 182, 129], [135, 224, 192], [208, 169, 247]], dtype=np.uint8
)
SIZE = 32
MIN_SIGNAL = 24
GRID = np.arange(SIZE)[None, :]


def read_idx(paths, prefix):
    with gzip.open(paths[prefix + "-images-idx3-ubyte.gz"], "rb") as f:
        magic, count, h, w = struct.unpack(">4I", f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8).reshape(count, h, w)
    with gzip.open(paths[prefix + "-labels-idx1-ubyte.gz"], "rb") as f:
        magic2, n = struct.unpack(">2I", f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    if (magic, h, w, magic2, n, len(labels)) != (2051, 28, 28, 2049, count, count):
        raise ValueError("Invalid Fashion-MNIST file")
    return images, labels


def split(paths):
    raw, y = read_idx(paths, "train")
    test, ty = read_idx(paths, "t10k")
    if len(raw) != 60000 or len(test) != 10000:
        raise ValueError("Unexpected split size")
    seen = {sha256(x).digest() for x in test}
    unique_test = len(seen)
    keep = []
    for i, x in enumerate(raw):
        key = sha256(x).digest()
        if key not in seen:
            keep.append(i)
            seen.add(key)
    idx = np.random.default_rng(SEED).permutation(keep)
    train, val = idx[5000:29000], idx[:5000]
    audit = dict(
        raw_train=len(raw),
        raw_test=len(test),
        unique_test=unique_test,
        duplicate_or_overlap=len(raw) - len(idx),
        train=len(train),
        validation=len(val),
        unused=len(idx) - len(train) - len(val),
        test=len(test),
        cases_per_item=len(CASES),
    )
    return ((raw[train], y[train]), (raw[val], y[val]), (test, ty)), audit


def partners(images, labels, rng):
    """Derange within each class and split. No identical counterpart is permitted."""
    other = np.empty(len(labels), dtype=int)
    for k in np.unique(labels):
        ids = rng.permutation(np.flatnonzero(labels == k))
        for shift in range(1, len(ids)):
            alt = np.roll(ids, shift)
            if not (images[ids] == images[alt]).all(axis=(1, 2)).any():
                other[ids] = alt
                break
        else:
            raise ValueError("No distinct same-category partner")
    return other


def pad(images):
    return np.pad(np.where(images >= MIN_SIGNAL, images, 0), ((0, 0), (2, 2), (2, 2)))


def composite(gray, colors):
    return np.where(gray[..., None] > 0, gray[..., None], colors[:, None, None, :])


def inspect(rgb, requested):
    """This toy sensor assumes grayscale objects on chromatic, flat backgrounds."""
    background = np.ptp(rgb, axis=-1) > 10
    match = (np.abs(rgb.astype(np.int16) - requested[:, None, None, :]) <= 12).all(axis=-1)
    count = background.sum((1, 2))
    matches = np.logical_and(match, background).sum((1, 2))
    content = np.where(background, 0, rgb[..., 0])
    ok = (count > 0) & (matches >= 0.98 * count) & (content.sum((1, 2)) > 0)
    return content, ok


def damage(items, rng):
    """Remove a patch covering at least 6% of the visible foreground."""
    out = items.copy()
    for item in out:
        ys, xs = np.nonzero(item)
        for size in (4, 5, 6, 7, 8, 16):
            p = rng.integers(len(xs))
            x, y = xs[p], ys[p]
            patch = item[max(0, y - size) : y + size + 1, max(0, x - size) : x + size + 1]
            if len(xs) * 0.06 <= np.count_nonzero(patch) < len(xs):
                patch.fill(0)
                break
        else:
            item[ys[: int(np.ceil(len(xs) * 0.10))], xs[: int(np.ceil(len(xs) * 0.10))]] = 0
    return out


def edits(original, substitute, cases, rng):
    """The image-only verifier sees no case, palette or class IDs."""
    n = len(original)
    ref = pad(original)
    candidate = ref.copy()
    swap = cases == 1
    damaged = cases == 2
    candidate[swap] = pad(substitute[swap])
    candidate[damaged] = damage(candidate[damaged], rng)
    # A good edit can move the subject by up to two pixels and change exposure.
    dx, dy = rng.integers(-2, 3, (2, n, 1))
    candidate = candidate[
        np.arange(n)[:, None, None],
        ((GRID - dy) % SIZE)[:, :, None],
        ((GRID - dx) % SIZE)[:, None, :],
    ]
    gain = rng.uniform(0.84, 1.16, (n, 1, 1))
    noise = rng.normal(0, 4.0, candidate.shape)
    candidate = np.where(candidate > 0, np.clip(candidate * gain + noise, 1, 255), 0).astype(
        np.uint8
    )
    requested = rng.integers(len(PALETTE), size=n)
    actual = (requested + (cases == 3)) % len(PALETTE)
    rgb = composite(candidate, PALETTE[actual])
    extracted, ok = inspect(rgb, PALETTE[requested])
    return np.stack((ref, extracted), axis=1), ok, rgb, PALETTE[requested]

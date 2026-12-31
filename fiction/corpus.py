"""Build disjoint examples in a cloud process. No corpus is shipped or written to disk."""

import json
import re
import time
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import chain, zip_longest
from pathlib import Path
from random import Random

from .task import SEED, SPEECH, compact, grams, han, validate

HERE = Path(__file__).parent
BOOKS = json.loads((HERE / "books.json").read_text(encoding="utf8"))
GAP = 18
NORMALIZE = str.maketrans("「」『』﹁﹂﹃﹄﹗﹖?!", "“”‘’“”‘’！？？！")
CHAPTER = re.compile(r"(?m)^[ \t　]*第[零一二三四五六七八九十百〇廿卅两\d 　]{1,9}回[^\n]*")
NOISE = re.compile(
    r"[A-Za-z0-9□■○◇●〓◆＊※【】�#*<>\[\]{}()（）]|第.{1,6}回|"
    r"下回分解|此回|回目|欲知后事|待续|校注|按语|本书|译者|编者|版权所有|"
    r"([^\u3400-\u9fff])\1{3,}"
)
QUOTE = re.compile(r"“([^“”]{5,28})”")
COMPLETE = re.compile(r"[。？！][”’]?")
NON_NARRATIVE = re.compile(r"“[^“”]*”")


@dataclass(frozen=True)
class Scene:
    book: int
    block: int
    start: int
    opening: str
    line: str
    target: str

    @property
    def end(self):
        return self.start + len(self.opening) + len(self.target)

    def record(self):
        return [self.book, self.block, self.start, self.opening, self.line, self.target]


def raw_url(book):
    if not re.fullmatch(r"GITenberg/-+_[0-9]+", book["repo"]) or not re.fullmatch(
        r"[0-9a-f]{40}", book["revision"]
    ):
        raise ValueError("bad edition pin")
    return f"https://raw.githubusercontent.com/{book['repo']}/{book['revision']}/{book['id']}-0.txt"


def check_edition(book, raw):
    if len(raw) != book["size"] or sha256(raw).hexdigest() != book["sha256"]:
        raise ValueError(f"Edition changed: {book['id']}")
    return raw.decode("utf-8-sig").replace("\r\n", "\n")


def fetch(book):
    import requests

    for attempt in range(3):
        try:
            raw = bytearray()
            with requests.get(
                raw_url(book), timeout=(12, 45), stream=True, allow_redirects=False
            ) as r:
                r.raise_for_status()
                for part in r.iter_content(65536):
                    raw.extend(part)
                    if len(raw) > book["size"]:
                        raise ValueError("oversized text")
            return check_edition(book, raw)
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def blocks(text, simplify):
    """Drop book notices, title lines and prefaces. Do not assume a complete edition."""
    first = text.index("*** START OF")
    end = text.index("*** END OF", first)
    body = text[first:end]
    chunks = CHAPTER.split(body)[1:]
    if not chunks:
        raise ValueError("no chapter markers")
    for number, chunk in enumerate(chunks, 1):
        chunk = re.sub(r"\s+", "", chunk).translate(NORMALIZE)
        if len(chunk) > 300:
            yield number, simplify(chunk)


def clean(fragment):
    if not fragment or NOISE.search(fragment) or not COMPLETE.search(fragment[-2:]):
        return False
    if fragment[0] in "，。、！？：；”’…—" or not fragment.endswith(("。", "？", "！", "”")):
        return False
    # Work locally so an OCR error early in a chapter cannot spoil the whole chapter.
    outside = NON_NARRATIVE.sub("", fragment)
    if "“" in outside or "”" in outside or fragment.count("‘") != fragment.count("’"):
        return False
    return len(han(fragment)) >= len(fragment) * 0.63


def choices(points, low, high, ideal):
    return sorted(
        points[bisect_left(points, low) : bisect_right(points, high)],
        key=lambda i: (abs(i - ideal), i),
    )


def extract(book_id, number, text):
    """Find complete dialogue surrounded by consecutive prose, then skip the used span."""
    points = [0, *(m.end() for m in COMPLETE.finditer(text))]
    used = 0
    for q in QUOTE.finditer(text):
        line = q.group(1)
        if q.start() < used + 75 or not SPEECH.fullmatch(line) or len(han(line)) < 4:
            continue
        left, right = q.span()
        if NOISE.search(line):
            continue
        for middle in choices(points, max(used + 48, left - 110), left - 26, left - 65):
            pre = text[middle:left]
            if len(han(NON_NARRATIVE.sub("", pre))) < 8:
                continue
            opening_start = next(
                (
                    v
                    for v in choices(points, max(used, middle - 144), middle - 48, middle - 89)
                    if clean(text[v:middle]) and line not in text[v:middle]
                ),
                None,
            )
            if opening_start is None:
                continue
            stop = next(
                (
                    v
                    for v in choices(
                        points,
                        max(right + 28, middle + 110),
                        min(right + 116, middle + 212),
                        middle + 158,
                    )
                    if clean(text[middle:v])
                    and text[middle:v].count(line) == 1
                    and len(han(NON_NARRATIVE.sub("", text[right:v]))) >= 8
                    and min(len(han(pre)), len(han(text[right:v]))) >= 15
                ),
                None,
            )
            if stop is None:
                continue
            scene = Scene(
                book_id, number, opening_start, text[opening_start:middle], line, text[middle:stop]
            )
            validate(scene.opening, scene.line)
            yield scene
            used = stop
            break


def signature(rows):
    h = sha256()
    for row in rows:
        h.update((compact(row.record()) + "\n").encode())
    return h.hexdigest()


def summary(rows):
    return {
        "examples": len(rows),
        "books": {str(k): v for k, v in sorted(Counter(s.book for s in rows).items())},
        "opening_chars": sum(len(r.opening) for r in rows),
        "target_chars": sum(len(r.target) for r in rows),
        "line_chars": sum(len(r.line) for r in rows),
        "sha256": signature(rows),
    }


def filter_disjoint(candidates):
    # Include the unused training candidates in the overlap screen for the test book.
    seen = set()
    lines = set()
    for s in candidates:
        chars = han(s.opening + s.target)
        keys = set(grams(chars, GAP))
        if s.line in lines or not keys.isdisjoint(seen):
            continue
        seen.update(keys)
        lines.add(s.line)
        yield s


def prepare(n_train, n_test, reader=fetch):
    from opencc import OpenCC

    if n_train <= 0 or n_test <= 0:
        raise ValueError("positive sizes required")
    convert = OpenCC("t2s").convert
    by_book = {}
    available = {}
    rng = Random(SEED)
    for book in BOOKS:
        rows = [
            r for num, text in blocks(reader(book), convert) for r in extract(book["id"], num, text)
        ]
        rng.shuffle(rows)
        by_book[book["id"]] = rows
        available[str(book["id"])] = len(rows)
        print(book["title"], len(rows), "candidate scenes", flush=True)

    def interleaved(split):
        groups = [by_book[b["id"]] for b in BOOKS if b["split"] == split]
        return (x for group in zip_longest(*groups) for x in group if x is not None)

    # Select training material without ever looking at the held-out novel.
    test_ids = {b["id"] for b in BOOKS if b["split"] == "test"}
    training, held = [], []
    for row in filter_disjoint(chain(interleaved("train"), interleaved("test"))):
        is_test = row.book in test_ids
        output = held if is_test else training
        if len(output) < (n_test if is_test else n_train):
            output.append(row)
        if len(held) == n_test:
            break
    if len(training) != n_train or len(held) != n_test:
        raise ValueError(f"insufficient scenes: {len(training)} train and {len(held)} test")
    rng.shuffle(training)
    report = {
        "candidate_counts": available,
        "shared_han_window_rejected": GAP,
        "train": summary(training),
        "test": summary(held),
    }
    return training, held, report

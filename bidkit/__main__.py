"""Inspect a synthetic case or create a source-linked draft from your own snippets."""

import argparse
from pathlib import Path

from .assistant import Assistant
from .demo import ARCHIVE, CASE, SECOND
from .export import write_draft
from .protocol import read_json


def load(path):
    return read_json(Path(path).read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="artifacts")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--example", choices=["first", "second"], default="first")
    group.add_argument("--case", help="UTF-8 JSON of clauses and notices")
    parser.add_argument("--archive", help="UTF-8 JSON of available materials")
    parser.add_argument("--out", help="new folder for trace.json and checklist.csv")
    parser.add_argument("--top-k", type=int, default=2)
    args = parser.parse_args()
    if bool(args.case) != bool(args.archive):
        parser.error("provide --case and --archive together")
    if args.out and Path(args.out).exists():
        parser.error("--out must be a new folder")
    case = load(args.case) if args.case else (CASE if args.example == "first" else SECOND)
    archive = load(args.archive) if args.archive else ARCHIVE
    result = Assistant(args.weights).review(case, archive, args.top_k)
    for r in result["核对清单"]:
        hits = " / ".join(d["材料编号"] for d in r["候选材料"]) or "—"
        print(r["补遗编号"], r["标段"], r["动作建议"], r["原条款编号"], "候选", hits, r["复核提示"] or "")
    if args.out:
        write_draft(result, args.out)
    print("清单仅供核对，请人工确认原件及生效顺序。")


if __name__ == "__main__":
    main()

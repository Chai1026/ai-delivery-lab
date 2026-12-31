"""Write a Chinese scene. Download the public adapter with python -m fiction.bundle fetch first."""

import argparse

from bidkit.models import gpu

from .author import STRENGTH, draft
from .model import load, tokenizer
from .task import SEED
from .workshop import review
from .write import PROMPTS, display, pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", default="artifacts/fiction")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--example", choices=[s["id"] for s in PROMPTS])
    choice.add_argument("--opening")
    parser.add_argument("--line")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument(
        "--greedy",
        action="store_true",
        help="Original full adapter and unconstrained greedy comparison",
    )
    parser.add_argument("--strength", type=float, help="Scale for sampling in (0,1]")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    try:
        opening, line = pair(args.opening, args.line, args.example or "ferry")
        if args.strength is not None and (args.greedy or not 0 < args.strength <= 1):
            raise ValueError("Use --strength in (0,1] with sampling only")
        if not 0 <= args.seed < 2**32:
            raise ValueError("invalid seed")
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    gpu()
    model, tok = load(args.adapter), tokenizer()
    print(f"开头　{opening}\n指定台词　“{line}”")
    result = draft(
        model,
        tok,
        opening,
        line,
        compare=args.compare,
        creative=not args.greedy,
        seed=args.seed,
        strength=args.strength or STRENGTH,
    )
    display(result)
    for note in review(result):
        print("改稿提示　" + note)


if __name__ == "__main__":
    main()

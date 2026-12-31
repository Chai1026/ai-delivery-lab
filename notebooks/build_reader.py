"""Build a readable, navigable edition of the 96 frozen outputs. Standard library only."""

import argparse
import json
from hashlib import sha256
from html import escape

from fiction.protocol import ROOT
from fiction.task import digest
from fiction.write import PROMPTS

DOCS = ROOT / "docs"
DEST = DOCS / "fiction-reader.md"
NOTEBOOK = "https://colab.research.google.com/github/Chai1026/ai-delivery-lab/blob/v1.1.0/notebooks/fiction.ipynb"


def records(file, log):
    raw = (DOCS / "examples" / file).read_bytes()
    meta = json.loads((DOCS / log).read_bytes())
    if (
        sha256(raw).hexdigest() != meta["answers_sha256"]
        or digest(PROMPTS) != meta["prompts_sha256"]
    ):
        raise ValueError("Unexpected input version")
    rows = json.loads(raw)
    for fixed, pair in zip(PROMPTS, rows, strict=True):
        if any(pair[k] != v for k, v in fixed.items()):
            raise ValueError("An opening or line has changed")
    return rows


def passage(arm, phrase):
    raw = arm["text"]
    # Keep punctuation and content. Markdown trailing spaces become explicit line breaks.
    text = "<br>".join(escape(line.rstrip(), quote=False) for line in raw.split("\n"))
    exact = escape(phrase, quote=False)
    return text.replace(exact, f"<strong>{exact}</strong>")


def build():
    current = records("drafts.json", "fiction-writing.json")
    original = records("fiction.json", "fiction-comparison.json")
    out = [
        '<a id="contents"></a>',
        "# 伏笔续写 · 双稿对读",
        "一个故事开头，一句指定台词。读完两份续稿，可以回头找找原先埋下的线索。前四个故事各试了两句台词，看看换一句话会怎样改变后面的事。",
        f"[自己动手写]({NOTEBOOK}) · [训练方法和局限](fiction.md) · [默认稿原始记录](examples/drafts.json) · [初始稿原始记录](examples/fiction.json)",
        "以下均为模型输出。正文用写作笔记本的默认设置，展开后能看最初的贪心解码稿，包括重复和没写完的例子。加粗仅标出字句和引号完全匹配的位置。两种设置都保留了每题的第一次生成。",
    ]
    titles = [
        f"[{i:02}　{p['title']}](#case-{p['id']})" for i, p in enumerate(PROMPTS, 1)
    ]
    out.extend("　·　".join(titles[i : i + 4]) for i in range(0, len(titles), 4))
    for i, (pair, initial) in enumerate(zip(current, original, strict=True), 1):
        quote = f"“{pair['line']}”"
        out.extend(
            [
                "---",
                f'<a id="case-{pair["id"]}"></a>',
                f"## {i:02}　{pair['title']}",
                f"> {pair['opening']}",
                f"指定台词　**{quote}**",
                "**底座**",
                passage(pair["base"], quote),
                "**载入小说 LoRA**",
                passage(pair["tuned"], quote),
                "<details>\n<summary>展开初始设置的两份稿子</summary>",
                "**底座 · 初始设置**",
                passage(initial["base"], quote),
                "**完整 LoRA · 初始设置**",
                passage(initial["tuned"], quote),
                "</details>",
            ]
        )
        others = [
            p
            for p in PROMPTS
            if p["opening"] == pair["opening"] and p["id"] != pair["id"]
        ]
        links = ["[回到目录](#contents)"]
        if others:
            other = others[0]
            links.insert(0, f"[同一开头，改成“{other['line']}”](#case-{other['id']})")
        out.append(" · ".join(links))
    return "\n\n".join(out) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    body = build()
    if args.check:
        if DEST.read_text(encoding="utf8") != body:
            raise SystemExit("The reader is out of sync.")
        print("Verified all 24 paired prompts under both settings.")
    else:
        DEST.write_text(body, encoding="utf8")

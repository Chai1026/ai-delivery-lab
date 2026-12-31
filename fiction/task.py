"""One scene, one required line, no automatic edits to a model's response."""

import json
import re
from collections import Counter
from hashlib import sha256

BASE = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
SEED = 1026
SYSTEM = (
    "你在写一部旧时白话小说。接着上文写一个场景，约一百五十字。"
    "先用动作或细节铺垫，让人物在中段原样说出指定台词一次，再写出后续反应。"
    "台词用双引号。只写续文，不抄开头，不加标题、说明或小结。"
)
HAN = re.compile(r"[\u3400-\u9fff]")
SPEECH = re.compile(r"[^“”「」『』\"‘’\s<>。！？]{4,27}[。！？]")


def compact(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(obj):
    return sha256(compact(obj).encode()).hexdigest()


def validate(opening, line):
    for s in (opening, line):
        if not isinstance(s, str) or any(c in s for c in ("<|", "|>", "\x00", "\r", "\n")):
            raise ValueError("请用单行普通文本，去掉特殊控制符。")
    if not 18 <= len(opening) <= 400 or len(HAN.findall(opening)) < 12:
        raise ValueError("开头请写 18 至 400 个字符，至少 12 个汉字。")
    if not SPEECH.fullmatch(line) or len(HAN.findall(line)) < 4:
        raise ValueError("台词请写 5 至 28 个字符，至少 4 个汉字，不加引号，末尾用。！？之一。")
    if line in opening:
        raise ValueError("这句台词已在开头出现，请换一句。")


def messages(opening, line):
    validate(opening, line)
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"上文：{opening}\n指定台词：“{line}”"},
    ]


def prompt(tokenizer, opening, line):
    text = tokenizer.apply_chat_template(
        messages(opening, line), tokenize=False, add_generation_prompt=True
    )
    return tokenizer.encode(text, add_special_tokens=False)


def encode(tokenizer, scene):
    prefix = prompt(tokenizer, scene.opening, scene.line)
    answer = tokenizer.encode(scene.target, add_special_tokens=False) + [tokenizer.eos_token_id]
    if len(prefix) + len(answer) > 768:
        raise ValueError("Unexpectedly long training scene. Never truncate an answer.")
    return prefix, answer


def han(text):
    return "".join(HAN.findall(text))


def grams(text, width):
    return (text[i : i + width] for i in range(len(text) - width + 1))


def assess(opening, line, response):
    """Literal checks, never an assessment of the quality of a piece of fiction."""
    phrase = f"“{line}”"
    valid = response.count(line) == 1 and phrase in response
    pre, _, post = response.partition(phrase)
    before = len(han(pre)) if valid else None
    after = len(han(post)) if valid else None
    chars = han(response)
    counts = Counter(grams(chars, 4))
    repeated = sum(n - 1 for n in counts.values())
    return {
        "exact_once": valid,
        "before_han": before,
        "after_han": after,
        "in_scene": valid and min(before, after) >= 15,
        "length": len(response.strip()),
        "copies_opening_16": bool(set(grams(han(opening), 16)).intersection(grams(chars, 16))),
        "repeated_4gram_share": round(repeated / max(1, len(chars) - 3), 5),
    }

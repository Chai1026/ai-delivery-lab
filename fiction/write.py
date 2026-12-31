"""Generate a continuation with optional baseline output. No forced words or reranking."""

import json
from contextlib import nullcontext
from pathlib import Path

from .task import SEED, assess, prompt, validate

PROMPTS = json.loads(Path(__file__).with_name("prompts.json").read_text(encoding="utf8"))
GREEDY = {"max_new_tokens": 288, "do_sample": False, "num_beams": 1, "repetition_penalty": 1.05}


def sample_for(name):
    match = next((row for row in PROMPTS if row["id"] == name), None)
    if match is None:
        raise ValueError("unknown example")
    return dict(match)


def pair(opening=None, line=None, example="ferry"):
    if opening is None and line is None:
        result = sample_for(example)
        return result["opening"], result["line"]
    if not isinstance(opening, str) or not isinstance(line, str):
        raise TypeError("请同时填写开头和台词。")
    opening = opening.strip()
    line = line.strip()
    if line.startswith("“") and line.endswith("”"):
        line = line[1:-1].strip()
    validate(opening, line)
    return opening, line


def generate(model, tok, opening, line, *, base=False, creative=False, seed=SEED):
    import torch
    from transformers import GenerationConfig

    indices = prompt(tok, opening, line)
    if len(indices) > 1024:
        raise ValueError("请把开头缩短一些。")
    if not 0 <= seed < 2**32:
        raise ValueError("random seed outside [0, 2**32)")
    options = dict(GREEDY)
    if creative:
        torch.manual_seed(seed)
        options.update(do_sample=True, temperature=0.8, top_p=0.9, top_k=30)
    eos = model.generation_config.eos_token_id
    ends = eos if isinstance(eos, list) else [eos]
    config = GenerationConfig(
        **options, use_cache=True, pad_token_id=tok.pad_token_id, eos_token_id=eos
    )
    ids = torch.tensor([indices], device=model.device)
    model.eval()
    with torch.inference_mode(), model.disable_adapter() if base else nullcontext():
        output = model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=config
        )[0, len(indices) :].tolist()
    text = tok.decode(output, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return {
        "text": text,
        "tokens": len(output),
        "ended": bool(output) and output[-1] in ends,
        "checks": assess(opening, line, text),
    }


def draft(model, tok, opening, line, *, compare=False, creative=False, seed=SEED):
    validate(opening, line)
    options = {"creative": creative, "seed": seed}
    result = {"opening": opening, "line": line}
    if compare:
        result["base"] = generate(model, tok, opening, line, base=True, **options)
    result["tuned"] = generate(model, tok, opening, line, **options)
    return result


def display(result):
    for key, title in [("base", "原始底座"), ("tuned", "加载小说 LoRA")]:
        if key not in result:
            continue
        part = result[key]
        print(f"\n—— {title} ——\n")
        print(part["text"])
        check = part["checks"]
        if check["exact_once"]:
            print(
                f"\n指定台词出现一次，前有 {check['before_han']} 个汉字，后有 {check['after_han']} 个汉字。"
            )
        else:
            print("\n请检查台词，原句、标点、引号或出现次数未满足要求。")
        if not part["ended"]:
            print("已到生成长度上限，段落可能未写完。")
        if check["copies_opening_16"]:
            print("含开头已有的连续 16 个汉字，请检查重复。")

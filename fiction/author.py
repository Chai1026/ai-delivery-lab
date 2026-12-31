"""Interactive drafting. Keep the original greedy comparison in fiction.write unmodified."""

from contextlib import contextmanager

from .task import SEED, assess, prompt, validate
from .write import GREEDY
from .write import draft as original

SAMPLING = {**GREEDY, "do_sample": True, "temperature": 0.8, "top_p": 0.9, "top_k": 40}
NGRAM = 6
STRENGTH = 0.55


class ContinuationOnly:
    """Keep prompt tokens out of the repetition filter so the requested line stays possible."""

    def __init__(self, prefix_length, processor):
        self.start = prefix_length
        self.processor = processor

    def __call__(self, input_ids, scores):
        generated = input_ids[:, self.start :]
        if generated.shape[-1] < NGRAM:
            return scores
        return self.processor(generated, scores)


@contextmanager
def scaled(model, factor):
    """Temporarily attenuate the single loaded adapter, including on failed generations."""
    from peft.tuners.lora.layer import LoraLayer

    if not 0 < factor <= 1:
        raise ValueError("LoRA strength must be in (0, 1].")
    layers = [
        m
        for m in model.modules()
        if isinstance(m, LoraLayer) and "default" in m.scaling
    ]
    if len(layers) != 144:
        raise ValueError("Unexpected adapter layout")
    saved = [layer.scaling["default"] for layer in layers]
    try:
        for layer in layers:
            layer.set_scale("default", factor)
        yield
    finally:
        for layer, value in zip(layers, saved, strict=True):
            layer.scaling["default"] = value


def draft(
    model,
    tok,
    opening,
    line,
    *,
    compare=False,
    creative=True,
    seed=SEED,
    strength=STRENGTH,
):
    if not creative:
        return original(model, tok, opening, line, compare=compare, seed=seed)
    validate(opening, line)
    if not isinstance(seed, int) or not 0 <= seed < 2**32 or not 0 < strength <= 1:
        raise ValueError("请检查随机种子和 LoRA 强度。")
    import torch
    from transformers import GenerationConfig, NoRepeatNGramLogitsProcessor

    ids = prompt(tok, opening, line)
    if len(ids) > 1024:
        raise ValueError("请把开头缩短一些。")
    prefix = torch.tensor([ids], device=model.device)
    eos = model.generation_config.eos_token_id
    stops = eos if isinstance(eos, list) else [eos]
    config = GenerationConfig(
        **SAMPLING, use_cache=True, pad_token_id=tok.pad_token_id, eos_token_id=eos
    )
    model.eval()
    pair = {"opening": opening, "line": line}
    for arm in ("base", "tuned") if compare else ("tuned",):
        processor = ContinuationOnly(len(ids), NoRepeatNGramLogitsProcessor(NGRAM))
        torch.manual_seed(seed)
        mode = model.disable_adapter() if arm == "base" else scaled(model, strength)
        with torch.inference_mode(), mode:
            answer = model.generate(
                input_ids=prefix,
                attention_mask=torch.ones_like(prefix),
                generation_config=config,
                logits_processor=[processor],
            )[0, len(ids) :].tolist()
        text = tok.decode(
            answer, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        pair[arm] = {
            "text": text,
            "tokens": len(answer),
            "ended": bool(answer) and answer[-1] in stops,
            "checks": assess(opening, line, text),
        }
    return pair

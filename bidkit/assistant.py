"""Turn model pointers into a source-linked draft. No decisions are applied automatically."""

from pathlib import Path

from .config import AMEND, MAX_OUTPUT, SEARCH
from .models import embed, gpu, reload_adapter
from .protocol import encode_prompt, plan, validate_archive, validate_case


class Assistant:
    """Load both adapters once. Each case must supply its own authorised document set."""

    def __init__(self, weights):
        gpu()
        self.root = Path(weights)
        self.chat, self.linker = reload_adapter(AMEND, self.root / AMEND.name)
        self.tok, self.search = reload_adapter(SEARCH, self.root / SEARCH.name)

    def generate(self, case):
        import torch

        ids = encode_prompt(self.chat, case)
        with torch.inference_mode():
            prompt = torch.tensor([ids], device=gpu())
            output = self.linker.generate(
                input_ids=prompt,
                attention_mask=torch.ones_like(prompt),
                max_new_tokens=MAX_OUTPUT,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                pad_token_id=self.chat.pad_token_id,
                eos_token_id=self.chat.eos_token_id,
                temperature=None,
                top_p=None,
                top_k=None,
            )
        response = output[0, len(ids) :].tolist()
        # An incomplete turn must not silently become a valid decision.
        if not response or response[-1] != self.chat.eos_token_id:
            return ""
        return self.chat.decode(response[:-1], skip_special_tokens=False).strip()

    def candidates(self, text, docs, top_k):
        import torch

        if not docs:
            return []
        names = list(docs)
        with torch.inference_mode():
            q = embed(self.tok, self.search, [text], query=True)
            scores = []
            for i in range(0, len(names), 32):
                part = [docs[k] for k in names[i : i + 32]]
                vectors = embed(self.tok, self.search, part)
                scores += (vectors @ q[0]).cpu().tolist()
        order = sorted(range(len(names)), key=lambda i: (-scores[i], names[i]))
        return [{"材料编号": names[i], "材料摘要": docs[names[i]]} for i in order[:top_k]]

    def review(self, case, archive, top_k=2):
        validate_case(case)
        validate_archive(archive)
        if type(top_k) is not int or not 1 <= top_k <= 10:
            raise ValueError("choose a candidate count between 1 and 10")
        raw = self.generate(case)
        rows = plan(case, raw)
        for row in rows:
            row["候选材料"] = []
            if not row["检索请求"]:
                continue
            # Enforce lot boundaries before embedding and ranking. Never fall back across lots.
            matching = {key: body for key, (lot, body) in archive.items() if row["标段"] == lot}
            if not matching:
                row["复核提示"] = "该标段暂无材料，需补录"
                continue
            row["候选材料"] = self.candidates(row["检索请求"], matching, top_k)
        return {"原始输入": case, "模型原始回答": raw, "核对清单": rows, "状态": "待人工确认"}

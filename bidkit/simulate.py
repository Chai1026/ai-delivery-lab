"""Build original synthetic records lazily. Nothing writes a dataset to disk."""

import random
from .domain import TOPICS, sibling
from .protocol import UNSCOPED

LOTS = (
    ("一标段", "二标段", "三标段"),
    ("A包", "B包", "C包"),
    ("施工一标", "施工二标", "施工三标"),
    ("北区", "东区", "西区"),
)
STYLES = ("原件扫描件", "盖章复印件", "彩色影印件", "签章电子版", "可核验的电子件")
BUY = (
    "请随投标文件提交{}。",
    "附件中需包含{}。",
    "{}应单独成册。",
    "请附上{}。",
    "投标时，{}必不可少。",
    "申请人应备齐{}。",
    "请将{}上传到材料区。",
    "资格响应材料中列入{}。",
    "由响应方出具{}。",
    "本包需另附{}。",
)
REPLACE = (
    "将{alias}的要求调整为：提交{new}，{extra}。",
    "关于{alias}，不再限定原格式。现须提交{new}并{extra}。",
    "原列{alias}不变，但提交方式改用{new}，并{extra}。",
    "请按新口径准备{alias}：{new}，且{extra}。",
    "对{alias}作如下修正：仅接受{new}；{extra}。",
    "有单位咨询{alias}的形式。答复：统一改按{new}报送，{extra}。",
    "原{alias}一项以本次为准，需交{new}并{extra}。",
    "{alias}现改为提供{new}，还应{extra}，其余要求不调整。",
    "本次仅调整{alias}：由原提交方式变更为{new}，{extra}。",
)
CANCEL = (
    "原要求的{alias}现予删除。",
    "本次可免于提交{alias}。",
    "不再要求另附{alias}，其他部分照旧。",
    "关于{alias}是否需要提交？答：该项取消。",
    "删去有关{alias}的报送要求。",
    "本次调整后无需提供{alias}。",
    "撤销对{alias}的要求。",
    "请忽略原文中须附{alias}的表述，本次不收取。",
    "{alias}从本标段材料明细中移除。",
)
KEEP = (
    "{alias}仍执行招标文件原规定。",
    "有关{alias}的条件维持不变。",
    "能否不提供{alias}？答：不可免交，按原文办理。",
    "有人提出取消{alias}。答：不采纳，现有要求继续适用。",
    "就{alias}答复如下：无需修改原条款。",
    "本次未取消{alias}，提交要求与原公告一致。",
    "{alias}不作调整。",
    "对放宽{alias}的建议不予采纳，本项照旧。",
)
ADD = (
    "除原有清单之外，新增{alias}，{extra}。",
    "原清单未列此项，现补充要求提供{alias}。",
    "另增一项独立材料：{alias}。",
    "本次追加此前未要求的{alias}，{extra}。",
    "请在既有要求之外另附{alias}。",
    "新设一项材料要求：{alias}，需{extra}。",
    "在现有各项之外加交{alias}。",
)
AMBIGUOUS = (
    "{alias}能否改交{new}？",
    "有投标人提议取消{alias}，回复待发。",
    "关于是否提供{alias}，后续将另行明确。",
    "有人问{alias}可否暂时免交，暂无答复。",
    "{alias}的报送办法仍在讨论，最终以书面通知为准。",
    "尚不确定是否调整{alias}，请关注后续公告。",
)
NO_SCOPE = ("{alias}可以不交，具体对应哪个标段待确认。", "前文所称{alias}改交{new}。")
ANON = ("前述证明材料请重新提交。", "删除其中一项材料，具体以附件为准。", "此前要求改用电子件。")


def request(rng, topic):
    name = rng.choice((topic.label, *topic.aliases))
    style = rng.choice(STYLES)
    obj = rng.choice([f"{name}的{style}", f"{name}（{style}）", f"{name}，形式为{style}", name])
    return rng.choice(BUY).format(obj)


def _render(rng, templates, topic):
    return rng.choice(templates).format(
        alias=rng.choice(topic.aliases), new=rng.choice(STYLES), extra=rng.choice(topic.extra)
    )


def amendment(rng):
    """Generate a scope collision, a same-lot topic decoy and one to three directives."""
    lots = rng.sample(rng.choice(LOTS), 2)
    focus = rng.choice(TOPICS)
    near = sibling(rng, focus)
    keys = [(lots[0], focus), (lots[1], focus), (lots[0], near)]
    universe = [(lot, topic) for lot in lots for topic in TOPICS]
    keys += rng.sample([p for p in universe if p not in keys], rng.randint(0, 4))
    rng.shuffle(keys)
    chosen = rng.sample(range(1, 18), len(keys)) if rng.random() < 0.32 else range(1, len(keys) + 1)
    lookup = {p: f"R{j}" for p, j in zip(keys, chosen)}
    source = {lookup[p]: [p[0], request(rng, p[1])] for p in keys}
    missing = [p for p in universe if p not in lookup]
    first = (rng.choice(lots), focus) if rng.random() < 0.68 else rng.choice(keys)
    rest = [p for p in keys if p != first]
    selected = [first] + rng.sample(rest, rng.choices([0, 1, 2], weights=[42, 37, 21])[0])
    changes, target, used = {}, {}, set()
    for idx, p in enumerate(selected, 1):
        lot, topic = p
        ref = lookup[p]
        tag = f"N{idx}"
        action = rng.choices(["替换", "取消", "保留", "新增", "待核"], [33, 20, 17, 12, 18])[0]
        if action == "待核":
            kind = rng.randrange(5)
            if kind == 0:
                lot, topic = rng.choice([p for p in missing if p not in used])
                used.add((lot, topic))
                msg = _render(rng, REPLACE + CANCEL, topic)
            elif kind == 1:
                lot = UNSCOPED
                msg = _render(rng, NO_SCOPE, topic)
            elif kind == 2:
                related = [t for scope, t in keys if scope == lot and t != topic]
                if related:
                    msg = f"同时撤销{rng.choice(topic.aliases)}及{rng.choice(rng.choice(related).aliases)}两项。"
                else:
                    msg = rng.choice(ANON)
            elif kind == 3:
                msg = rng.choice(ANON)
            else:
                msg = _render(rng, AMBIGUOUS, topic)
            ref = "-"
        elif action == "新增":
            lot, topic = rng.choice([p for p in missing if p not in used])
            used.add((lot, topic))
            msg = _render(rng, ADD, topic)
            ref = "-"
        else:
            msg = _render(rng, {"替换": REPLACE, "取消": CANCEL, "保留": KEEP}[action], topic)
        changes[tag] = [lot, msg]
        target[tag] = [action, ref]
    return {"原条款": source, "补遗": changes}, target


def _filing(rng, topic):
    desc = rng.choice(topic.filings)
    label = rng.choice(
        ("已归档", "存档", "归档索引", "附件说明", "卷内文件", "文件摘要", "材料库", "项目档案")
    )
    return f"{label} {rng.randint(1, 99):02d} ｜{desc}。"


def retrieval_group(rng, n):
    """Hard examples include lexically attractive blank forms and sibling categories."""
    if not 2 <= n <= len(TOPICS):
        raise ValueError("batch must cover 2 to 20 distinct intents")
    chosen = rng.sample(TOPICS, n)
    queries, passages, positives = [], [], []
    for t in chosen:
        q = rng.choice([request(rng, t), _render(rng, REPLACE, t), _render(rng, ADD, t)])
        queries.append(q)
        passages.append(_filing(rng, t))
        positives.append(t)
        other = sibling(rng, t)
        passages.append(_filing(rng, other))
        positives.append(other)
        stub = rng.choice(
            (
                "空白样式，尚未签发",
                "仅供填报参考，未提交正式文件",
                "待归档事项清单，并非证明原件",
                "样表，关键内容未填",
                "编制说明，不含原件",
                "目录占位，未收到文件",
            )
        )
        passages.append(f"{rng.choice(t.aliases)}｜{stub}。")
        positives.append(None)
    # A near-negative for one query may be correct for a different query.
    mask = [[topic == doc for doc in positives] for topic in chosen]
    return queries, passages, mask


def stream(seed):
    rng = random.Random(seed)
    while True:
        yield amendment(rng)

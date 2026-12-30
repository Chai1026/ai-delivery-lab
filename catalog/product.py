"""Human review is mandatory. Non-visual attributes only come from a merchant."""

from .prepare import CATEGORIES, COLORS
from bidkit.protocol import read_json

KINDS = tuple(dict.fromkeys(CATEGORIES.values()))
PALETTE = tuple(dict.fromkeys(COLORS.values()))
INSTRUCTION = (
    "从这张家居商品主图判断商品类目与色系。类目选自"
    + "、".join(KINDS)
    + "。色系选自"
    + "、".join(PALETTE)
    + "。仅返回JSON，键依次为类目、色系。"
)
FIELDS = ("类目", "色系", "尺寸", "材质", "货号")


def validate_facts(facts):
    if not isinstance(facts, dict) or not set(facts).issubset(FIELDS):
        raise ValueError("merchant fields: " + " / ".join(FIELDS))
    for k, v in facts.items():
        if not isinstance(v, str) or len(v) > 72 or not v.strip() or any(c in v for c in "\r\n\x00"):
            raise ValueError("invalid merchant value")
        if k in ("类目", "色系") and v not in (KINDS if k == "类目" else PALETTE):
            raise ValueError("use a supported merchant label")
    return facts


def draft(raw, facts=None):
    verified = validate_facts({} if facts is None else facts)
    issues = []
    try:
        data = read_json(raw)
        if (
            not isinstance(data, dict)
            or set(data) != {"类目", "色系"}
            or data["类目"] not in KINDS
            or data["色系"] not in PALETTE
        ):
            raise ValueError("out of vocabulary")
    except (KeyError, ValueError, TypeError, RecursionError):
        data = {}
        issues.append("模型没有给出可用字段，请人工核对商品图")
    for key in ("类目", "色系"):
        if key in data and key in verified and data[key] != verified[key]:
            issues.append(f"{key}冲突：图片建议{data[key]}，商家填写{verified[key]}")
    return {
        "图片建议": data,
        "建议品名": data["色系"] + data["类目"] if data and not issues else None,
        "商家提供": verified,
        "待补充": [k for k in FIELDS if k not in verified and k not in data],
        "需核对": issues,
        "状态": "有疑问，暂停填写" if issues else "草稿，需人工确认",
    }

"""Immutable upstream revisions and training defaults. No weights are vendored."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Recipe:
    name: str
    model: str
    revision: str
    modules: tuple[str, ...]
    rank: int
    lr: float
    batch: int
    accumulate: int
    steps: int


AMEND = Recipe(
    "amend",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    ("q_proj", "k_proj", "v_proj", "o_proj"),
    8,
    2e-4,
    4,
    4,
    180,
)
SEARCH = Recipe(
    "search",
    "BAAI/bge-small-zh-v1.5",
    "7999e1d3359715c523056ef9478215996d62a620",
    ("query", "key", "value"),
    16,
    2e-4,
    12,
    1,
    200,
)
RECIPES = {x.name: x for x in (AMEND, SEARCH)}
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
SEED = 1026
MAX_INPUT = 896
MAX_OUTPUT = 224

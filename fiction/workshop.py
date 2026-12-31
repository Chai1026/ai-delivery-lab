"""In-memory manuscript and revision controls for the Colab form."""

from .author import draft
from .write import pair

ACTIONS = ("新开一篇", "续写下一段", "重写末段")


def context(text, size=380):
    """Keep a short recent window, cutting on a sentence boundary when possible."""
    flat = "".join(text.splitlines()).strip()
    if len(flat) <= size:
        return flat
    tail = flat[-size:]
    for idx, char in enumerate(tail[:110]):
        if char in "。！？":
            cut = idx + 1
            if tail[cut : cut + 1] == "”":
                cut += 1
            return tail[cut:]
    return tail


def compose(model, tok, pages, action, opening, line, **options):
    """Return a new list only on success. Failed inputs never replace a previous draft."""
    if action not in ACTIONS:
        raise ValueError("未知的写作方式。")
    if action != ACTIONS[0] and len(pages) < 2:
        raise ValueError("请先新开一篇。")
    if action == ACTIONS[0]:
        start, line = pair(opening, line)
        previous = [start]
    else:
        previous = list(pages if action == ACTIONS[1] else pages[:-1])
        start, line = pair(context("".join(previous)), line)
    answer = draft(model, tok, start, line, **options)
    text = answer["tuned"]["text"].strip()
    if not text:
        raise ValueError("模型没有生成正文，已保留原稿。")
    return [*previous, text], answer


def review(result):
    """Give the author concrete editing cues. No automated rewriting or quality score."""
    notes = []
    answer = result["tuned"]
    check = answer["checks"]
    if check["exact_once"]:
        if check["before_han"] < 15:
            notes.append(
                "人物很快就开口了。可以在台词前补一个动作，说明他为什么在此刻说话。"
            )
        if check["after_han"] < 15:
            notes.append("台词后就收住了。可以接上对方的反应，或写出这句话带来的变化。")
    else:
        notes.append("先核对指定台词的字句、标点、引号和出现次数。")
    if check["repeated_4gram_share"] >= 0.12:
        notes.append(
            "有多处相同的四字片段。看看人物是否在反复问答，删掉没有推进情节的部分。"
        )
    if check["copies_opening_16"]:
        notes.append("续文有一段与开头相同，可以从新出现的动作起笔。")
    if not answer["ended"]:
        notes.append("续文达到了词元上限。请检查末句是否完整。")
    return notes


class Manuscript:
    """One session, one manuscript, one undo. Validation and inference failures are atomic."""

    def __init__(self):
        self.pages = []
        self._backup = None

    def write(self, model, tok, action, opening, line, **options):
        fresh, result = compose(
            model, tok, self.pages, action, opening, line, **options
        )
        self._backup, self.pages = self.pages, fresh
        return result

    def undo(self):
        if self._backup is None:
            raise ValueError("没有可撤销的版本，当前稿件已保留。")
        self.pages, self._backup = self._backup, None

    def text(self):
        return "\n\n".join(self.pages)

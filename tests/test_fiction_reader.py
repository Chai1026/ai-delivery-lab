import json
import re
import unittest
from html import unescape

from notebooks.build_reader import DEST, DOCS, build


class ReaderTest(unittest.TestCase):
    def test_reading_edition_preserves_all_outputs_and_targets(self):
        source = DEST.read_text(encoding="utf-8")
        self.assertEqual(source, build())
        self.assertEqual(source.count("<details>"), 24)
        self.assertEqual(source.count("</details>"), 24)
        links = set(re.findall(r"\]\(#([a-z-]+)\)", source))
        targets = re.findall(r'<a id="([a-z-]+)"></a>', source)
        self.assertEqual(links, set(targets))
        self.assertEqual(len(targets), 25)
        text = unescape(
            source.replace("<br>", "\n")
            .replace("<strong>", "")
            .replace("</strong>", "")
        )
        for name in ("drafts", "fiction"):
            data = json.loads((DOCS / "examples" / f"{name}.json").read_bytes())
            for row in data:
                self.assertIn(row["opening"], text)
                self.assertIn(row["line"], text)
                for arm in ("base", "tuned"):
                    answer = "\n".join(
                        line.rstrip() for line in row[arm]["text"].split("\n")
                    )
                    self.assertIn(answer, text)


if __name__ == "__main__":
    unittest.main()

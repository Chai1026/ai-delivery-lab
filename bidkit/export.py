"""Portable draft exports, without document uploads or formula-capable CSV cells."""

import csv
import json
from pathlib import Path


FIELDS = (
    "补遗编号",
    "标段",
    "动作建议",
    "原条款编号",
    "原文",
    "补遗原文",
    "复核提示",
    "候选材料",
    "状态",
    "经办人",
    "复核意见",
)


def safe_cell(value):
    if value is None:
        return ""
    s = str(value)
    if s != "-" and (
        s.lstrip().startswith(("=", "+", "-", "@", "＝", "＋", "－", "＠"))
        or s.startswith(("\t", "\n", "\r"))
    ):
        s = "'" + s
    return s


def write_draft(result, directory):
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=False)
    (out / "trace.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )
    with (out / "checklist.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for row in result["核对清单"]:
            display = dict(row)
            display["候选材料"] = "\n".join(
                f"{d['材料编号']} ｜ {d['材料摘要']}" for d in row["候选材料"]
            )
            display["状态"] = result["状态"]
            writer.writerow([safe_cell(display.get(key)) for key in FIELDS])

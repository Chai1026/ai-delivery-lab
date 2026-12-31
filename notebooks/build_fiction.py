"""Build or check the small, output-free Colab notebook from the published file set."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks" / "fiction.ipynb"
TAG = "v1.1.0"
PROJECT = "Chai1026/ai-delivery-lab"


def inputs():
    paths = sorted(
        [
            p.relative_to(ROOT).as_posix()
            for folder in ("fiction", "bidkit")
            for p in (ROOT / folder).glob("*.py")
        ]
        + [
            "docs/Apache-2.0.txt",
            "docs/training/fiction.json",
            "fiction/MODEL_CARD.md",
            "fiction/books.json",
            "fiction/prompts.json",
            "fiction/release.json",
            "fiction/requirements.txt",
            "requirements.txt",
        ]
    )
    return {rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in paths}


def cell(role, name, body):
    data = {
        "cell_type": role,
        "id": "fiction-" + name,
        "metadata": {"id": "fiction-" + name},
        "source": body.strip().splitlines(keepends=True),
    }
    if role == "code":
        data.update(execution_count=None, outputs=[])
    return data


INTRO = """
# 伏笔续写

先给人物一句必须说的话，再看看这句话前后会发生什么。输入是故事开头和指定台词，输出是一段旧时白话风格的中文小说。微调了 Qwen3-4B-Instruct-2507 的注意力层。

**先试一段**　选择标准 T4 确认可使用免费资源，然后点「全部运行」。默认用相同种子采样，先显示底座再显示微调版。两稿都限制续文中完整重复的六词元片段。第二格加载模型后，可以只改最后一格反复试写。没有 GPU 时在下载前停止。免费算力随账号和时段变化。

**继续写**　在最后一格选择「续写下一段」，换一句新台词，再运行该格。选择「重写末段」可以保留前文，替换最后的续写。每次只将最近约 380 个字符交给模型。选择“撤销上次生成”可退回一步，不会再请求生成。勾选 show_manuscript 可在生成后显示全文。新开一篇会替换旧稿，切换或断开会话前请先复制要保留的内容。

**重训**　在新的 T4 运行时里将第一格改为「重新训练」。程序会直接在云端读取五部清代白话小说和单独留作检验的《九命奇冤》，准备 2,048 条训练样本、128 条留存样本并从底座训练 256 步。试用模式不下载小说。

本笔记下载公开源码、底座与适配器，代码不挂载云盘，不需要填写令牌。请使用可以交给云端处理的材料。作品可能重复、偏题或带有年代局限，发布前请自行审读。完成后在「代码执行程序」菜单断开连接并删除运行时。

[训练说明与全部试写](https://github.com/Chai1026/ai-delivery-lab/blob/v1.1.0/docs/fiction.md) · [下载 LoRA](https://github.com/Chai1026/ai-delivery-lab/releases/tag/v1.1.0) · [免费资源说明](https://research.google.com/colaboratory/faq.html?hl=zh-CN)
"""

BOOT = r'''
# @title 1 · 准备云端环境
from pathlib import Path
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import zipfile
import requests

mode = "试用已训练模型"  # @param ["试用已训练模型", "重新训练"]
if mode not in ("试用已训练模型","重新训练"):
    raise ValueError("请选择有效模式。")
if not Path("/content").is_dir() or sys.version_info < (3,13):
    raise RuntimeError("请在 Google Colab 的 Python 3.13 或更新的云端运行时中打开。")
if "fiction" in sys.modules:
    raise RuntimeError("环境已载入。试写请只运行第三格。切换模式请先保存稿件，再用新的云端运行时。")
subprocess.run([sys.executable, "-c", """
import torch
if not torch.cuda.is_available():
    raise RuntimeError("没有 CUDA GPU。确认有免费资源后，请选择标准 T4 再试。")
print("GPU",torch.cuda.get_device_name(0))
"""], check=True)

workspace = Path(tempfile.mkdtemp(prefix="chai-fiction-",dir="/content"))
code = workspace/"src"
weights = workspace/"adapters"
os.environ.update(HF_HOME="/content/chai-fiction-hf",HF_HUB_DISABLE_XET="1",
                  HF_HUB_DISABLE_PROGRESS_BARS="1",HF_HUB_DOWNLOAD_TIMEOUT="120",
                  HF_HUB_ETAG_TIMEOUT="45",TOKENIZERS_PARALLELISM="false",
                  WANDB_DISABLED="true",HF_HUB_DISABLE_TELEMETRY="1",
                  PYTORCH_ALLOC_CONF="expandable_segments:True")

# 只安装这一版本列出的文件，每份文件在写入和导入之前都核对摘要。
manifest = __FILE_HASHES__
source = "__SOURCE_URL__"
payload = bytearray()
with requests.get(source,stream=True,timeout=(20,90)) as remote:
    remote.raise_for_status()
    for part in remote.iter_content(65536):
        payload.extend(part)
        if len(payload)>3000000:
            raise ValueError("源码包异常大，已停止。")
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    if sum(item.file_size for item in archive.infolist())>6000000:
        raise ValueError("解压大小不符。")
    members = archive.namelist()
    for name,expected in manifest.items():
        matches=[path for path in members if path.partition("/")[2] == name]
        if len(matches)!=1 or not (code/name).resolve().is_relative_to(code):
            raise ValueError("源码包文件清单不符。")
        data=archive.read(matches[0])
        if hashlib.sha256(data).hexdigest()!=expected:
            raise ValueError("源码校验失败，请从发布页重新打开笔记本。")
        (code/name).parent.mkdir(parents=True,exist_ok=True)
        (code/name).write_bytes(data)
del payload
def run(*args):
    subprocess.run([sys.executable,"-u","-m",*map(str,args)],check=True,cwd=code)
run("pip","install","--quiet","--disable-pip-version-check","-r","fiction/requirements.txt")
sys.path.insert(0,str(code))
print("已校验",len(manifest),"份项目文件。")
'''

LOAD = r"""
# @title 2 · 加载发布的适配器，或从底座重新训练
if "writer_model" in globals():
    raise RuntimeError("模型已在显存中。请直接运行第三格试写。")
if mode == "重新训练":
    run("fiction.train","--out",weights)
else:
    run("fiction.bundle","fetch","--out",weights)
from fiction.model import load, tokenizer
from fiction.workshop import Manuscript, review
from fiction.write import display
writer_tokenizer = tokenizer()
writer_model = load(weights/"fiction")
book = Manuscript()
print("模型已就绪。")
"""

DRAFT = r"""
# @title 3 · 输入开头与台词，重复运行这一格即可写作
# @markdown 「新开一篇」会从下方开头开始，续写和重写会沿用本次稿件。撤销只可退一步。开头 18 至 400 个字符（至少 12 个汉字），台词 5 至 28 个字符（至少 4 个汉字），末尾用中文句号、问号或叹号。
action = "新开一篇"  # @param ["新开一篇", "续写下一段", "重写末段", "撤销上次生成"]
opening = __OPENING__  # @param {type:"string"}
line = __LINE__  # @param {type:"string"}
# @markdown 默认用写作设置。调整 seed 换写法，strength 调整微调风格的强度。取消勾选 creative 可复现最初的贪心解码，使用完整 LoRA 并忽略这两个选项。
compare_base = True  # @param {type:"boolean"}
creative = True  # @param {type:"boolean"}
strength = __SCALE__  # @param {type:"slider", min:0.1, max:1, step:0.05}
seed = 1026  # @param {type:"integer"}
show_manuscript = False  # @param {type:"boolean"}

if action == "撤销上次生成":
    book.undo()
    print("已恢复上一次生成前的稿件。请在下一次运行前改回写作方式。")
else:
    result = book.write(writer_model,writer_tokenizer,action,opening,line,
                        compare=compare_base,creative=creative,seed=seed,strength=strength)
    print("本段前文　"+result["opening"]+"\n指定台词　“"+result["line"]+"”")
    display(result)
    for note in review(result):
        print("改稿提示　"+note)
print("\n当前稿件共",max(0,len(book.pages)-1),"段续文。请核对人物、物件和因果关系。")
if show_manuscript or action == "撤销上次生成":
    print("\n—— 故事全文 ——\n")
    print(book.text() or "（空稿）")
"""


def build():
    prompt = json.loads((ROOT / "fiction/prompts.json").read_text(encoding="utf8"))[0]
    boot = BOOT.replace("__FILE_HASHES__", json.dumps(inputs(), indent=4)).replace(
        "__SOURCE_URL__", f"https://codeload.github.com/{PROJECT}/zip/refs/tags/{TAG}"
    )
    tree = ast.parse((ROOT / "fiction/author.py").read_text(encoding="utf8"))
    strength = next(
        node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and getattr(node.targets[0], "id", None) == "STRENGTH"
    )
    demo = (
        DRAFT.replace("__SCALE__", str(strength))
        .replace("__OPENING__", json.dumps(prompt["opening"], ensure_ascii=False))
        .replace("__LINE__", json.dumps(prompt["line"], ensure_ascii=False))
    )
    note = {
        "cells": [
            cell("markdown", "intro", INTRO),
            cell("code", "runtime", boot),
            cell("code", "load", LOAD),
            cell("code", "draft", demo),
        ],
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return json.dumps(note, ensure_ascii=False, indent=1) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = build()
    if args.check:
        if data != OUTPUT.read_text(encoding="utf8"):
            raise SystemExit("fiction notebook is out of sync")
        print("Notebook source pins verified.")
    else:
        OUTPUT.write_text(data, encoding="utf8")

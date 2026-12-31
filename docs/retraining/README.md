# 从公开版本重新训练

这里分别记录两件事。加载公开权重后，能否重现当时的回答？换一份空白的 LoRA，从底座重新训练，又会得到什么？原始训练日志和复训日志均保留云端导出的 `run.json`，时间为 UTC。

<a id="fiction"></a>

## 伏笔续写 · v1.1.0

[试写或复训](https://colab.research.google.com/github/Chai1026/ai-delivery-lab/blob/v1.1.0/notebooks/fiction.ipynb) · [复核记录](fiction-verification.json) · [24 组双稿](../fiction-reader.md) · [训练方法与局限](../fiction.md)

### 从公开权重重新生成

在同一个 Colab Tesla T4 会话里启动独立的 Python 进程，从 GitHub 匿名获取 [v1.1.0](https://github.com/Chai1026/ai-delivery-lab/releases/tag/v1.1.0) 的笔记本。按顺序执行三个代码单元，校验 32 份源码及依赖文件，在新的缓存目录加载底座，按[发布清单](../../fiction/release.json)校验 LoRA。默认题《夜渡》的两份稿件与存档相同。随后续写一段，重写末段，再撤销。前两段保持原样，撤销后回到第一次续写的版本。

再用同一份公开权重运行 `fiction.compare` 和 `fiction.gallery`。两套设置各 24 道题，每题生成底座稿和微调稿各一份。96 份续稿逐份匹配各自的原始回答，两份原稿文件和两份统计文件均与存档逐字节一致。

| 设置 | 底座稿相同 | 微调稿相同 | 原稿与统计 |
| --- | ---: | ---: | --- |
| 初始设置 | 24 / 24 | 24 / 24 | [原稿](../examples/fiction.json) · [统计及跨书留存结果](../fiction-comparison.json) |
| 写作设置 | 24 / 24 | 24 / 24 | [原稿](../examples/drafts.json) · [统计](../fiction-writing.json) |

### 从底座重新训练

再次下载同一版笔记本，用新进程和单独的工作目录运行“重新训练”。复用已经校验的底座缓存，重新取回小说、抽取样本并初始化 LoRA。两次训练的底座版本、训练代码、数据与顺序、超参数都相同。每次使用 2,048 条样本、252,383 个监督词元，进行 256 次更新。下面只统计训练循环的耗时。

| 项目 | [首次训练](../training/fiction.json) | [公开笔记本复训](fiction.json) |
| --- | ---: | ---: |
| 训练时间（UTC，2026-12-31） | 06:12:47 – 06:29:58 | 07:06:36 – 07:23:58 |
| 训练循环（秒） | 1,030.75 | 1,041.92 |
| 峰值张量显存（MiB） | 9,156.6 | 9,156.6 |
| 发生更新的投影数 | 144 | 144 |
| 末 8 步平均交叉熵 | 3.036536 | 3.036172 |
| 权重 SHA-256 前 16 位 | `2faba4250d7b3a98` | `8ec5c87498ca08f1` |

两次训练得到的适配器权重文件摘要不同。复训后只试了默认首题《夜渡》。底座稿与存档相同，两份微调稿的前 64 个字符相同，接下来故事走向不同。

| 《夜渡》中的船钱 | 两次微调的原文节选 |
| --- | --- |
| [发布权重](../examples/drafts.json) | 说罢，便把两个男人的船钱接了去，提了鸟笼，走进了巷子。 |
| [复训结果](fiction-verification.json) | 说罢，便把两个男人的船钱接过去，拿手去一摸，摸出两只银洋来，便道：“好！好！好！你们两个真是好心肠！” |

复训后的完整原文保存在复核记录的 `retraining.regenerated_pair`。完整 96 段的重放使用发布权重。

这是项目作者在同一台云端机器上的两次操作。固定了种子，未强制所有 GPU 算子采用确定性算法。换机器、驱动或依赖版本，输出可能变化。复现存档时请优先加载发布的权重。读者可以在含有这份记录的仓库根目录运行以下命令，只核对存档，不需要模型、网络或 GPU。

```bash
python -m unittest discover -s tests -p 'test_fiction_retraining.py'
```

## 投标补遗与商品上架 · v1.0.0

发布 [v1.0.0](https://github.com/Chai1026/ai-delivery-lab/releases/tag/v1.0.0) 后，在同一个 Colab T4 会话里，分别用新的笔记本内核运行“试用已训练模型”和“重新训练”。这是项目作者的复现记录。训练日志直接来自各次运行导出的 `run.json`，时间按 UTC 记录。

### 使用发布权重

在独立目录匿名获取 [v1.0.0 的源码](https://github.com/Chai1026/ai-delivery-lab/tree/v1.0.0)，按 [release.json](../../release.json) 验证三份压缩包。加载已发布权重，两组投标案例和三张商品图片生成的五份 JSON 与[保存的示例](../examples)逐字节一致。随后在空的底座缓存下分别执行了两个公开笔记本的试用模式。

### 从底座重新训练

重新训练模式从对应底座创建新的 LoRA。两个投标任务在内存重新生成训练数据，视觉任务重新取回官方存档、抽取图片并生成索引。训练输入的顺序、底座版本、训练代码的指纹和更新步数均可在两次记录中交叉核对。

| 任务 | 发布权重对应的训练 | 通过公开笔记本重新训练 | 两次输入的核对依据 |
| --- | --- | --- | --- |
| 补遗关联 | [180 步](../training/amend.json) | [180 步](amend.json) | `training_stream_sha256` |
| 证明检索 | [200 步](../training/search.json) | [200 步](search.json) | `training_stream_sha256` |
| 商品主图 | [202 步](../training/catalog.json) | [202 步](catalog.json) | `index_sha256` |

两个笔记本重新训练后，桥梁标和三张商品图生成的四份 JSON 都与仓库示例逐字节一致。桥梁标依然给出“替换 R3、取消 R2、待核”，地毯仍因颜色冲突而暂停填写。

重训得到的 BGE 权重与发布权重的文件摘要一致，Qwen2.5 和 Qwen3-VL 的文件摘要发生了变化。训练代码固定了随机种子，未强制所有算子使用确定性算法。相同的硬件、数据和配置也可能产生不同的权重。若要复用已发布的模型，请加载 [Release](https://github.com/Chai1026/ai-delivery-lab/releases/tag/v1.0.0) 中的适配器。

### 核对两次运行的输入和配置

以下命令在包含这份补充记录的仓库根目录执行。只读取 JSON 文件，无需模型、显卡或网络。

```python
import json
from pathlib import Path

for task in ("amend", "search", "catalog"):
    a, b = [
        json.loads((Path("docs") / run / f"{task}.json").read_text(encoding="utf-8"))
        for run in ("training", "retraining")
    ]
    data = "index_sha256" if task == "catalog" else "training_stream_sha256"
    for field in ("base", "revision", "source_sha256", data, "seed", "steps",
                  "rank", "learning_rate", "batch", "gradient_accumulation", "trainable"):
        if a[field] != b[field]:
            raise ValueError((task, field))
    same = a["files"]["adapter_model.safetensors"] == b["files"]["adapter_model.safetensors"]
    print(task, b["steps"], "steps, matching weight file", same)
```

这些记录说明训练流程能再次运行，未对真实投标或商品业务的效果作承诺。

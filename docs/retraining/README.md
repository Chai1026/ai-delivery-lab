# 从公开版本重新训练

发布 [v1.0.0](https://github.com/Chai1026/ai-delivery-lab/releases/tag/v1.0.0) 后，在同一个 Colab T4 会话里，分别用新的笔记本内核运行“试用已训练模型”和“重新训练”。这是项目作者的复现记录。训练日志直接来自各次运行导出的 `run.json`，时间按 UTC 记录。

## 使用发布权重

在独立目录匿名获取 [v1.0.0 的源码](https://github.com/Chai1026/ai-delivery-lab/tree/v1.0.0)，按 [release.json](../../release.json) 验证三份压缩包。加载已发布权重，两组投标案例和三张商品图片生成的五份 JSON 与[保存的示例](../examples)逐字节一致。随后在空的底座缓存下分别执行了两个公开笔记本的试用模式。

## 从底座重新训练

重新训练模式从对应底座创建新的 LoRA。两个投标任务在内存重新生成训练数据，视觉任务重新取回官方存档、抽取图片并生成索引。训练输入的顺序、底座版本、训练代码的指纹和更新步数均可在两次记录中交叉核对。

| 任务 | 发布权重对应的训练 | 通过公开笔记本重新训练 | 两次输入的核对依据 |
| --- | --- | --- | --- |
| 补遗关联 | [180 步](../training/amend.json) | [180 步](amend.json) | `training_stream_sha256` |
| 证明检索 | [200 步](../training/search.json) | [200 步](search.json) | `training_stream_sha256` |
| 商品主图 | [202 步](../training/catalog.json) | [202 步](catalog.json) | `index_sha256` |

两个笔记本重新训练后，桥梁标和三张商品图生成的四份 JSON 都与仓库示例逐字节一致。桥梁标依然给出“替换 R3、取消 R2、待核”，地毯仍因颜色冲突而暂停填写。

重训得到的 BGE 权重与发布权重的文件摘要一致，Qwen2.5 和 Qwen3-VL 的文件摘要发生了变化。训练代码固定了随机种子，未强制所有算子使用确定性算法。相同的硬件、数据和配置也可能产生不同的权重。若要复用已发布的模型，请加载 [Release](https://github.com/Chai1026/ai-delivery-lab/releases/tag/v1.0.0) 中的适配器。

## 核对两次运行的输入和配置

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

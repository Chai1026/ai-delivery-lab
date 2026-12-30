# 家居商品主图转上架草稿

[在 Colab 运行](https://colab.research.google.com/github/Chai1026/ai-delivery-lab/blob/main/notebooks/catalog.ipynb) · [训练记录](training/catalog.json) · [下载视觉 LoRA](https://github.com/Chai1026/ai-delivery-lab/releases/download/v1.0.0/catalog-lora.zip) · [返回两个项目](../README.md)

运营刚拿到一批家居商品的主图，有些款式还没有品名，有些档案里的颜色和照片看起来不一样。这个个人项目只让视觉模型填两个候选字段，**类目和色系**。程序把它们拼成临时品名。材质、尺寸、货号交给商家，出现冲突则暂停填写。

## 一张图，两种处理

三个例子都取自未参与训练的留存集。点开原始回答可以看到图片编号、源文件字节位置、校验值和完整草稿。示例只展示处理过程。

| [沙发的原始回答](examples/sofa.json) | [灯具的原始回答](examples/lamp.json) | [地毯的原始回答](examples/rug.json) |
| :---: | :---: | :---: |
| ![沙发主图](https://amazon-berkeley-objects.s3.amazonaws.com/images/small/5b/5b1a87ab.jpg) | ![灯具主图](https://amazon-berkeley-objects.s3.amazonaws.com/images/small/ae/ae5244ce.jpg) | ![地毯主图](https://amazon-berkeley-objects.s3.amazonaws.com/images/small/6c/6c487682.jpg) |
| 沙发 · 灰色 | 灯具 · 银色 | 地毯 · 米色 |
| `812+VPBi1lL` | `71pQdxO4o9L` | `A1K8JX+JebL` |

原图缩略图 © Amazon.com，来自 [Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 展示，未修改文件内容。图片 ID 见表格。数据筛选与中文标签处理见[署名和许可](../NOTICE.md)。

第三张地毯很能说明为什么要把两步拆开。模型从图片得到 `{"类目":"地毯","色系":"米色"}`，数据集的原始标准色归一后却是灰色。照片的光线、花纹和供应商的色系口径都有可能影响结果。

- 商家未提供资料时，系统生成“米色地毯”草稿，保留待补字段，等待确认。
- 以原记录的“灰色”作为商家输入时，程序保留灰色，显示图片建议“米色”，暂停生成品名。商家可以回看商品图和货号再决定。两次处理使用的是同一条模型输出。

这段代码只重放已保存的模型回答和业务规则，无需下载模型。

```python
from catalog.product import draft
from scripts.photo import metadata

raw = metadata("rug")["result"]["模型原始回答"]
print(draft(raw)["建议品名"])
print(draft(raw, {"色系": "灰色"}))
```

## 从商品档案到视觉训练

1. **取图和标签。** [准备脚本](../catalog/prepare.py)校验 ABO 官方 listing 存档和小图存档。在云端顺序读取元数据，以主图 ID 关联商品类别与英文标准色。类目合并为 10 类，颜色归一成 10 种。剔除多义标签、冲突主图和过小样本。训练输入只有图片和统一指令，商品标题、品牌和文件名不进提示词。
2. **控制重复。** 按商品标识、文件内容 SHA-256 和缩略图差分哈希去重，按类打乱、预留样本，每类最多取 260 张训练图。类内保留图片后再设上限。最终选了 1,605 张训练图，留存 215 张。差分哈希相同只是一条筛选规则，不能排除所有相似款式。
3. **微调视觉与语言的连接处。** 底座为 Qwen3-VL-2B-Instruct。冻结底座，在视觉合并层的输出投影和 28 层语言注意力的 q、v 投影加入 LoRA，一共 57 个位置，训练 1,654,784 个参数。训练器启动时检查注入层，避免只调到语言层。[模型与损失计算](../catalog/vision.py)
4. **让模型专注于回答。** 保留图像和提示词作为上下文，训练损失只覆盖中文 JSON 回答和结束符。逐条核对答案边界，按需计算尾部 logits。FP16 前向，LoRA 参数保留 FP32。每批 4 张，累积 4 次，末批按实际数量计算。rank 8，学习率 8e-5，2 轮，共 202 个更新步、3,210 次图片输入。[训练循环](../catalog/train.py)
5. **把预测交给业务规则。** [草稿模块](../catalog/product.py)校验字段名、允许的值和商家输入。模型额外生成材质或价格、缺少字段、重复键或给出未支持的类别时，整条建议交人核对。系统不会发布商品。

## 云端复现

在配有 CUDA GPU 的云端环境中按[根目录说明](../README.md#run)安装依赖。只体验时按字节范围读取三张缩略图，验证 SHA-256 后在内存解码，无需下载整套数据。

```bash
python -m scripts.fetch catalog
python -m scripts.photo sofa
python -m scripts.replay catalog --out runs/three-drafts
```

如有授权，可试自己的家居主图。商家记录为可选的 JSON，例如 `{"货号":"DEMO-082","色系":"灰色"}`，使用支持的字段和值。

```bash
python -m catalog photo.jpg --facts merchant.json --out draft.json
```

### 从底座重新训练

```bash
python -m catalog.prepare --cache /content/abo
python -m scripts.trace --cache /content/abo
python -m catalog.train --cache /content/abo --out runs/trained
python -m scripts.replay catalog --weights runs/trained --out runs/new-drafts
python -m scripts.pack catalog --weights runs/trained
```

源存档约 3.34 GB，另需底座及运行空间。使用临时云端磁盘。预处理保存的是图片偏移量与校验索引，无需把整个归档解成一批文件。

**适用范围**　训练使用单件家居商品的缩略主图和有限的类别、色系。多件同框、带花纹、强光、复杂背景或词表外商品都可能出现误判。模型可能把陌生物品归进现有类别。无法从图片验证尺寸、材质或货号，也不能以此确定准确色值。示例不代表生产表现。

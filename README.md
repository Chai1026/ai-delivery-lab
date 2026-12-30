# 投标补遗助手 · 家居商品上架草稿

两项中文模型微调练习，都从一道具体的业务问题开始。工程案例用虚构条款和证明材料，商品案例用公开的家居主图。训练在 Google Colab 的一张 Tesla T4 上完成。这里可以直接看原始输入、模型回答、训练代码和三份 LoRA 权重。

| 想看什么 | 输入和输出 | 在云端试用 |
| --- | --- | --- |
| [投标补遗改了哪一条？](docs/tender.md) | 对照条款和补遗，找到受影响的编号，在对应标段检索证明，导出核对清单。 | [打开投标笔记本](https://colab.research.google.com/github/Chai1026/ai-delivery-lab/blob/main/notebooks/tender.ipynb) |
| [一张主图能填哪些上架字段？](docs/catalog.md) | 从图片提取类目和色系，拼出建议品名，保留待补信息。 | [打开商品笔记本](https://colab.research.google.com/github/Chai1026/ai-delivery-lab/blob/main/notebooks/catalog.ipynb) |

**只想看结果**　[桥梁标核对清单](docs/examples/bridge.json) · [设备增补清单](docs/examples/equipment.json) · [三张商品图与草稿](docs/catalog.md) · [下载适配器](https://github.com/Chai1026/ai-delivery-lab/releases/tag/v1.0.0)

**想核对训练过程**　[首轮训练日志](docs/training) · [用公开笔记本重新训练的记录](docs/retraining/README.md)

## 01　投标补遗助手

桥梁标和道路标各有一条完全相同的验收要求。新补遗只调整桥梁标，还取消了参保证明。另一个标段的投标人问能不能只交合同首页，尚未得到正式答复。

```json
{"N1":["替换","R3"],"N2":["取消","R2"],"N3":["待核","-"]}
```

这是 [Qwen 微调后返回的原文](docs/examples/bridge.json)。程序根据编号取回原条款，先按标段过滤材料，再交给微调过的 BGE 排序。第一份候选是附签章、通过意见和验收日期的桥梁竣工验收单。取消项和未答复问题均跳过检索。

**技术取舍**　用监督微调学习动作和编号，减少改写原文的机会。检索模型用相似文书和空白样表作干扰项，通过多正例对比学习区分真正的证明材料。程序检查跨标段引用和多次修改，最终交给编标人核对。

[模拟数据如何生成](bidkit/simulate.py) · [两个训练目标](bidkit/train.py) · [原文关联与复核规则](bidkit/protocol.py) · [完整案例](docs/tender.md)

## 02　家居商品上架草稿

| ![灰色沙发](https://amazon-berkeley-objects.s3.amazonaws.com/images/small/5b/5b1a87ab.jpg) | ![银色灯具](https://amazon-berkeley-objects.s3.amazonaws.com/images/small/ae/ae5244ce.jpg) | ![有多种色调的地毯](https://amazon-berkeley-objects.s3.amazonaws.com/images/small/6c/6c487682.jpg) |
| :---: | :---: | :---: |
| [灰色沙发](docs/examples/sofa.json) | [银色灯具](docs/examples/lamp.json) | [米色地毯](docs/examples/rug.json) |
| 还缺尺寸、材质、货号 | 还缺尺寸、材质、货号 | 档案写灰色，需确认 |

同一张地毯，模型看成米色，商品记录写的是灰色。程序保留两个来源，暂停生成品名。三个结果都来自未用于训练的主图。表内文字为模型建议和后续处理示范。

**技术取舍**　商品名不进提示词，只给模型看图和统一指令。在 Qwen3-VL 的视觉合并层及语言注意力层注入 LoRA，只训练回答部分。程序只接收支持的类目和色系，尺寸、材质和货号由商家提供。

[公开数据处理](catalog/prepare.py) · [视觉层与语言层 LoRA](catalog/vision.py) · [草稿规则](catalog/product.py) · [完整案例与图片署名](docs/catalog.md)

图片 © Amazon.com，来自 [Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。原始缩略图未改动，图片编号见链接内的记录。感谢[数据集制作团队](NOTICE.md)。

## 下载权重与训练记录

| 底座模型 | 训练输入 | 更新步数 | 可训练参数 | 适配器 | 原始日志 |
| --- | ---: | ---: | ---: | --- | --- |
| Qwen2.5-1.5B-Instruct | 2,880 组模拟条款与补遗 | 180 | 2,179,072 | [amend · 8.06 MB](https://github.com/Chai1026/ai-delivery-lab/releases/download/v1.0.0/amend-lora.zip) | [JSON](docs/training/amend.json) |
| BAAI/bge-small-zh-v1.5 | 2,400 次模拟查询 | 200 | 196,608 | [search · 0.74 MB](https://github.com/Chai1026/ai-delivery-lab/releases/download/v1.0.0/search-lora.zip) | [JSON](docs/training/search.json) |
| Qwen3-VL-2B-Instruct | 1,605 张公开图片，2 轮 | 202 | 1,654,784 | [catalog · 6.12 MB](https://github.com/Chai1026/ai-delivery-lab/releases/download/v1.0.0/catalog-lora.zip) | [JSON](docs/training/catalog.json) |

每个 ZIP 包含 PEFT 配置、LoRA 的 Safetensors 权重、训练记录及许可。底座从对应官方模型仓库按固定版本加载。下载脚本按 [release.json](release.json) 验证大小和 SHA-256，再逐项核对包内文件。训练日志记录了数据指纹、训练源代码指纹、每段训练损失、GPU 型号、显存占用和版本信息。训练损失只描述优化过程。

<a id="run"></a>
## 运行与重新训练

**最简单的方式**　在上方打开对应的 Colab 笔记本。选择标准 T4 运行时，确认有可用的免费额度，点“全部运行”。默认为试用已训练模型。要从底座开始训练，选择“重新训练”，在新云端会话执行。可用资源随账号和时段变化，见 [Colab 说明](https://research.google.com/colaboratory/faq.html)。

<details>
<summary>在有 CUDA GPU 的云主机中运行命令</summary>

使用 Python 3.13 及匹配的 PyTorch CUDA 环境。实训为 PyTorch 2.14.1+cu130、Transformers 5.24.1、PEFT 0.22.0。下载模型前会检查 CUDA。若在自己的机器运行，下载内容会放在该机器上。

```bash
git clone --branch v1.0.0 --depth 1 https://github.com/Chai1026/ai-delivery-lab.git
cd ai-delivery-lab
python -m pip install -r requirements.txt

# 投标，两份适配器
python -m scripts.fetch tender
python -m bidkit --example first --out runs/first

# 家居，一份适配器和单张公开样图
python -m scripts.fetch catalog
python -m scripts.photo sofa
```

从头训练的命令见[投标训练说明](docs/tender.md)和[视觉训练说明](docs/catalog.md)。训练器不会覆盖已有的输出目录。数据选择和代码可以核对。即使使用同一张显卡，从头重训的权重也未必逐字节相同。

</details>

<details>
<summary>无需 GPU，检查训练源、数据生成顺序及业务规则</summary>

在仓库根目录使用标准 Python 库执行以下命令，不访问网络。

```bash
python -m unittest discover -s tests
python -m scripts.trace
```

脚本在内存中重建投标样本，核对其摘要和训练记录。视觉部分检查版本、存档指纹配置、训练日志与样本计数。需要核对真实图片索引时，在已经运行 `catalog.prepare` 的云主机加上 `--cache /content/abo`。

</details>

## 使用边界和许可

这是两个个人模拟项目。没有使用客户文件，也没有接入真实投标或商品发布系统。演示展示具体的输入输出，不能据此保证其他文件或图片的表现。请勿将敏感材料提交到共享运行时。所有结果都要由业务人员确认。

[代码 MIT](LICENSE) · [底座、适配器、数据及工具说明](NOTICE.md) · [Apache 2.0](docs/Apache-2.0.txt)

### English

Two independent Chinese-language fine-tuning projects. One connects bid amendments to their original clauses, then retrieves supporting documents within the correct lot. The other turns a household product photo into a draft listing and flags conflicting merchant fields. The three adapters were trained on a single Colab T4 using synthetic tender data and public ABO images. [Download the adapters](https://github.com/Chai1026/ai-delivery-lab/releases/tag/v1.0.0) or inspect the [run records](docs/training) and [raw examples](docs/examples). Neither workflow submits or publishes anything.

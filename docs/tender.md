# 投标补遗助手

[在 Colab 运行](https://colab.research.google.com/github/Chai1026/ai-delivery-lab/blob/main/notebooks/tender.ipynb) · [看完整输入](../bidkit/demo.py) · [下载模型](https://github.com/Chai1026/ai-delivery-lab/releases/tag/v1.0.0) · [返回两个项目](../README.md)

编标人刚按旧文件备好材料，新的补遗又改了要求。最费时间的是找出它改了**哪个标段的哪一条**，再回头翻一遍已经备好的证明。这个个人项目把两步拆开，分别训练了语言模型和检索模型。项目及材料均为模拟。

## 一次实际运行

[完整输出](examples/bridge.json)来自加载两份 LoRA 后的推理。输入里有两条内容完全相同的验收要求。R3 属于桥梁标，R4 属于道路标。另有一则对道路标的提问，尚未收到正式答复。

| 编号 | 补遗原文 | Qwen 的建议 | 后续处理 |
| --- | --- | --- | --- |
| N1 · 桥梁标 | 同类业绩的验收凭证，现调整为提供附有验收结论和日期的签章扫描件。 | 替换 R3 | 仅查桥梁标，第一份候选是 M01 东港跨河桥工程竣工验收单。 |
| N2 · 桥梁标 | 原列项目经理的参保证明，本次不再收取。 | 取消 R2 | 停止检索，保留旧条款给人核对。 |
| N3 · 道路标 | 问：施工合同只附首页可否？本轮未作正式答复。 | 待核 | 等正式答复，不往清单里填猜测。 |

以下是模型原始输出，未添加解释。

```json
{"N1":["替换","R3"],"N2":["取消","R2"],"N3":["待核","-"]}
```

M01 摘要写有签章、通过意见和验收日期。第二份候选 M06 只是业主满意度回函。两份候选都要回到原件人工核实，检索排位本身不能证明符合要求。[另一组例子](examples/equipment.json)包括新加设备表、驳回免交申请和标段不明。

## 为什么分两次训练

**先把变更落到编号。** 让生成模型重写整条要求，容易改错日期或数字。这里 Qwen 只需要输出动作与编号，程序再从用户输入逐字取回原文。用 [20 类材料主题](../bidkit/domain.py)和[模拟器](../bidkit/simulate.py)构造同名跨标段、同标段相似材料、未答复问题和缺少原条款等场景。训练时随机排列条款和部分编号，减少把位置当成答案的机会。2,880 组输入含 5,170 条补遗。只有助手答案及结束符参与损失计算。

**再在指定范围内找证明。** 每批有 12 个查询、36 个候选段落。每个查询配一段有效材料、一段主题相近的材料和一份包含相同关键词的空白模板。相近材料也可能正好回答同批另一个查询，因此用主题生成多正例掩码，避免把它误当成负例。训练 BGE 的目标是提高匹配材料所占的概率总和。用归一化 CLS 向量做内积，温度为 0.035。查询端加检索前缀。

| 适配器 | 数据与显存策略 | 训练参数 | 训练记录 |
| --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | 每次 4 组，累积 4 次。冻结底座、FP16 前向、仅为答案所在后缀计算词表输出。 | 180 步，rank 8，q/k/v/o，2,179,072 个可训练参数 | [amend.json](training/amend.json) |
| BGE-small-zh-v1.5 | 2,400 条模拟查询，FP32，多正例对比学习 | 200 步，rank 16，query/key/value，196,608 个可训练参数 | [search.json](training/search.json) |

两份记录分别保存训练流的 SHA-256。用 `python -m scripts.trace` 可以按相同随机种子在内存中重建输入，并核对内容与顺序。手写演示不由训练器读取。模拟语料与演示属于同一业务领域，不能据此推断真实招标文件上的表现。

## 模型和程序各负责什么

1. 输入为切好段的原条款、补遗和按标段隔离的授权材料摘要。每批 1–12 条原文、1–4 条补遗，输入上限为 896 个词元。原始扫描件识别、文档切分和权限管理留给上游。
2. [输出协议](../bidkit/protocol.py)限定五种动作，检查缺项、重复键、未知编号和跨标段引用。结构或引用不合法时整批交人核对。同一条款收到多次改动时单列生效顺序问题。程序不会判断法律效力。
3. [检索流程](../bidkit/assistant.py)先按标段过滤候选，保留项用旧条款检索，替换和新增用补遗原文检索，取消或待核跳过。无同标段材料时提示补录。已有资料时只排候选，无法单凭排名判定缺件或合规。
4. [导出](../bidkit/export.py)同时保留原始输入、模型回答及带经办人和复核意见两列的 CSV。模型即使输出合法编号，仍可能找错同标段的条款，必须人工核对。不会自动改文件、删材料或发起投标。

## 在云端跑自己的模拟条款

先按[根目录说明](../README.md#run)装好依赖。以下命令在仓库根目录、带 CUDA 的云主机中执行。

```bash
python -m scripts.fetch tender
python -m bidkit --example first --out runs/bridge
python -m bidkit --example second --out runs/equipment
```

也可以按 [demo.py](../bidkit/demo.py) 的结构准备两个独立 JSON 文件，编号指向自己有权使用的材料。不要把涉密标书、人员信息或客户档案上传到公共笔记本。

```bash
python -m bidkit --case case.json --archive archive.json --top-k 2 --out runs/custom
```

### 从底座重新训练

```bash
python -m bidkit.train search --out runs/trained
python -m bidkit.train amend --out runs/trained
python -m scripts.replay tender --weights runs/trained --out runs/new-drafts
python -m scripts.pack search --weights runs/trained
python -m scripts.pack amend --weights runs/trained
```

每次训练写入新目录，防止覆盖上次实验。底座版本、注入层和超参数见 [config.py](../bidkit/config.py)。[完整训练循环](../bidkit/train.py)包含梯度累积、溢出重试、梯度裁剪、带预热的余弦学习率调度和保存后检查。

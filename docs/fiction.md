# 伏笔续写

**给定一句人物台词，能不能把说话前后的事也写出来？**

[打开写作笔记本](https://colab.research.google.com/github/Chai1026/ai-delivery-lab/blob/v1.1.0/notebooks/fiction.ipynb) · [下载 LoRA](https://github.com/Chai1026/ai-delivery-lab/releases/tag/v1.1.0) · [双稿对读 · 24 题](fiction-reader.md) · [查看训练日志](training/fiction.json) · [核对公开版本复训](retraining/README.md#fiction)

> 渡口的灯灭了三回，沈七才把船靠上石阶。岸上等着个青衣妇人，一手提了只空鸟笼，一手把两个人的船钱搁在跳板上。沈七望了望她身后，只有一条辘辘作响的空巷。

这是第一题的开头。试着让人物说出“回来的那个人不走水路。”再换成“这回换我来撑船。”看沈七如何接话，留意第二份船钱和空鸟笼有没有下文。

## 试写《夜渡》

以下是写作笔记本默认设置的完整输出。底座和微调版使用相同的指令、采样方法和种子。文中情节均为模型生成，未手动润色。

### 第一句　“回来的那个人不走水路。”

**底座**

> 沈七正欲开口，那妇人忽然抬头，目光如针，直刺进他眼底。她手指轻轻一颤，鸟笼里那只枯鸟扑棱着翅膀，跌落于地。风过处，巷口纸灯笼晃了晃，忽地熄灭。她声音冷得像冰，“回来的那个人不走水路。”沈七怔住，手心汗湿，脚下一滑，几乎跌入水边石缝。他抬头看天，云层压得低，仿佛压住了整条河。

**载入 LoRA**

> 沈七便道：“回来的那个人不走水路。”妇人听了，也便把眼珠一转，向沈七道：“你且别动，等我问问这二位。”说罢，便把两个男人的船钱接了去，提了鸟笼，走进了巷子。不多时，巷子口又闪出一个穿灰布衫的汉子来，也是提着一只空笼。沈七见他进巷，便道：“这人是那个？”

### 换一句话　“这回换我来撑船。”

**底座**

> 沈七正欲伸手去拿船桨，那妇人忽然抬头，目光穿过雾气，落在他脸上，唇角微动。她将鸟笼轻轻搭在肩头，声音如风拂竹：“这回换我来撑船。”沈七怔住，手悬在半空，心口一紧，仿佛听见水底有暗流翻涌。他低头看脚边湿泥，忽然笑了，说：“你早该知道，这船，是走不动的。”

**载入 LoRA**

> 沈七便道：“这回换我来撑船。”妇人却道：“不行，你已撑过四次了，这回得换我来撑。”沈七道：“你怎知我已撑过四次？”妇人笑道：“你不是撑过四次么？你撑的次数，比谁多一回呢！”沈七便道：“那你怎知我撑过四次？”妇女道：“你撑的船，我早看见了。”沈七听了这话，便觉诧异，便道：“那船上的船夫，不是我认的？”

## 自己写一段

1. 在 [Colab](https://colab.research.google.com/github/Chai1026/ai-delivery-lab/blob/v1.1.0/notebooks/fiction.ipynb) 选择标准 T4，确认有免费资源，点“全部运行”。首次需要在云端拉取约 8 GB 的底座。默认直接加载发布的适配器，不下载小说。没有 GPU 时程序在下载前停止。
2. 在最后一格改两项。开头用 18 至 400 个字符，至少 12 个汉字。台词用 5 至 28 个字符，至少 4 个汉字，结尾用中文句号、问号或叹号。填一句前文没有说过的话，不加引号。
3. 选“新开一篇”试写。保留 `compare_base`，可以同时看底座的回答。默认勾选 `creative`，可换一个整数种子或调整 `strength`。取消勾选可看初始的贪心解码版，使用完整 LoRA。每次改完只运行最后一格。
4. 想接着写，选择“续写下一段”，再换一句台词。想推翻最后一段，用“重写末段”。两种操作都会沿用已有稿件，忽略输入框中的开头。模型最多看到最近 380 个字符，尽量在句末切分。想恢复改动前的版本，选择“撤销上次生成”退回一步。生成出错时原稿不变。改稿提示会指出台词太靠前或靠后、重复以及截断等现象。需要自己核对人物、时间和物件。
5. 勾选 `show_manuscript` 可在本次生成后查看全文。请在开新篇或断开运行时之前复制要保留的稿件。笔记本不挂载云盘，不能替你恢复已经释放的会话。使用自己能授权处理的文本。

## 如何从原文造题

把现成的对白当作写作要求。输入只有之前发生的事和即将说出的一句话。目标是书中紧随前文的连续片段，包含台词前的铺垫、原句和人物后续的反应。这样可以直接在原书里找到参考续文，无需另一个模型代写训练标签。

| 作品与书目 | 作者 | 用途 | 入选片段 |
| --- | --- | --- | ---: |
| [官场现形记](https://www.gutenberg.org/ebooks/24138) | 李伯元 | 训练 | 575 |
| [老残游记](https://www.gutenberg.org/ebooks/25124) | 刘鹗 | 训练 | 149 |
| [儒林外史](https://www.gutenberg.org/ebooks/24032) | 吴敬梓 | 训练 | 471 |
| [儿女英雄传](https://www.gutenberg.org/ebooks/25327) | 文康 | 训练 | 586 |
| [文明小史](https://www.gutenberg.org/ebooks/25379) | 李伯元 | 训练 | 267 |
| [九命奇冤](https://www.gutenberg.org/ebooks/25402) | 吴趼人 | 留存 | 128 |

- [书目与数字化署名](../fiction/MODEL_CARD.md#source-texts)和[版本清单](../fiction/books.json)列出每份文件的来源。各书目页注明在美国的公版状态。原文从固定版本的 GITenberg 获取，先查字节数与 SHA-256。原书及切片均未收入仓库。使用者请自行确认所在地区对版本的适用规则。
- [选段程序](../fiction/corpus.py)按能识别的回目分块，跳过序和说明，清理空白，用 OpenCC 转为简体并统一引号。发现缺字标记、注释、引号不成对或跨回提示时会舍弃候选。老版本转录有断行和缺漏，不能保证覆盖整部书。
- 以一条完整对白为中心，抽取 48 至 144 个字符的上文、110 至 212 个字符的续文。台词在目标中只出现一次，前后各至少 15 个汉字。要求有引号外的叙述，不能把这些位置规则当作人物动机或因果成立的证据。
- 先按各书交替抽样，拒绝已用过的台词及含相同连续 18 个汉字的片段。先选训练样本，再处理整本留出的《九命奇冤》。独立的 24 道题在生成前已经固定。两类检查输入与本次训练样本均无相同的 18 字窗口。无法据此判断底座预训练时是否已读过这些作品。

## 训练了什么

冻结 [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) 的底座，在 36 层注意力的 Q、K、V 和输出投影上挂 LoRA。只训练 5,898,240 个参数。底座 FP16，适配器参数 FP32，启用梯度检查点。

| 设置 | 首轮运行 |
| --- | --- |
| 样本 / 目标字符 | 2,048 / 320,103 |
| 提示词元 / 有监督词元 | 346,588 / 252,383 |
| LoRA | rank 8，alpha 16，dropout 0.05 |
| 更新 | 1 轮，256 步，每步 4 条 × 2 次梯度累积 |
| 优化器 | AdamW，峰值学习率 0.00012，15 步预热后余弦衰减，权重衰减 0.01 |
| 设备与用时 | Tesla T4，更新用时 17 分 11 秒，峰值张量显存 9,156.6 MiB |

聊天模板、上文和指定台词只提供条件。只对续文及结束符计算交叉熵。输入里的台词不计损失，续文里再次出现的台词参与训练。每次更新按整批有效词元总数归一化，避免较短的小批次占太大比重。只在需要预测续文的位置计算词表投影，减少显存开销。

![首轮训练记录，横轴为参数更新步，纵轴为训练交叉熵](fiction-loss.svg)

曲线保留每个记录点。第 1 步单列，第 8 步是第 2 至 8 步的平均值，其后每 8 步一个均值。训练批次难度不同，曲线会波动。[训练器](../fiction/train.py) · [监督位置与拆批](../fiction/protocol.py) · [模型加载与投影](../fiction/model.py)

用公开权重重新生成的 96 段与首轮存档完全一致。随后从底座重新训练了 256 步。两次训练得到的适配器权重文件摘要不同。复训后再运行第三格，《夜渡》首题的底座稿与存档相同，微调稿发生了变化。[两次训练的日志和复核方法](retraining/README.md#fiction)

## 用相同条件对照

### 初次试写有什么问题

在《夜渡》第一题，完整强度的 LoRA 写出了指定台词，随后反复写“他怎么走的？”“他走的是陆路。”这段文字通过了逐字检查，却没有推动故事。初始 24 题中，底座有 24 题原样使用一次指定台词，完整 LoRA 只有 16 题。保留了[这批原稿](examples/fiction.json)，可以直接对照。

### 为写作调整生成方式

从第一轮发现重复以后，另拟了旱井、纸扎铺和药铺三题，试用 0.55、0.75 和 1.0 三种 LoRA 强度，每题每档只写一次。[九份试稿](examples/settings.json)完整保留。纸扎铺一题，0.55 版接住了落款和帖子，0.75 版又引出了老同窗和县太爷。药铺一题，完整强度版开头就说出了指定台词。综合这三题选择 0.55 做默认值，给读者留了滑块，不认为它在所有故事里都最好。

| 设置 | 初始对照 | 笔记本默认写作 |
| --- | --- | --- |
| 微调组 LoRA 强度 | 1.0 | 0.55 |
| 下一个词元 | 贪心选择 | 温度 0.8，top-p 0.9，top-k 40，种子 1026 |
| 重复处理 | 重复惩罚 1.05 | 同样的惩罚，另对新写的内容限制连续 6 个词元重复 |
| 原始输出 | [48 份初始续稿](examples/fiction.json) | [48 份写作续稿](examples/drafts.json) |
| 原始记录 | [贪心解码与原书损失](fiction-comparison.json) | [写作设置与计数](fiction-writing.json) |

同一道题里，底座组在同一份模型上禁用适配器，两组使用相同的输入、分词器和生成设置。上限均为 288 个新词元，不强制插入台词，也不重试或挑选答案。采样在每份续稿开始前重设种子。防重复只作用于生成的内容，否则模型可能无法写出输入中已经出现的台词。两套设置同时改了采样、重复限制和 LoRA 强度，不能把它们之间的差异归因于任一单项改动。

### 跨书的参考续文

这里固定完整 LoRA 强度 1.0，给定真实前文，在《九命奇冤》的 128 段中逐词元预测原书下一个词元。表中是词元平均负对数似然，使用自然对数，数值较低表示模型给原文分配的概率较高。第二行在计分时去掉与已知台词及其引号重叠的词元和结束符，台词仍在上下文里。

| 计分范围 | 词元 | 底座 | 微调后 |
| --- | ---: | ---: | ---: |
| 全部续文与结束符 | 16,190 | 4.3176 | 2.8995 |
| 扣除指定台词与结束符 | 14,411 | 4.8322 | 3.2498 |

### 24 道原创题

20 个开头中，夜渡、典当行、空戏台和错印各换过一次台词。同一组的两份续稿全部公开，包含没写完的情况。相同开头的两题彼此相关。第二次试写沿用第一批题目，便于追踪变化。这组题也影响了调整方向，不能据此估算在新题上的表现。

| 检查项 | 初始底座 | 初始 LoRA | 写作底座 | 写作 LoRA |
| --- | ---: | ---: | ---: | ---: |
| 原句一次 | 24 | 16 | 24 | 22 |
| 原句一次且前后各至少 15 个汉字 | 24 | 12 | 23 | 17 |
| 长度为 110 至 212 个字符 | 24 | 23 | 21 | 20 |
| 生成了结束符 | 24 | 23 | 24 | 24 |
| 续文长度中位数（字符） | 130.5 | 148 | 127 | 134.5 |
| 复用开头的连续 16 个汉字 | 0 | 0 | 0 | 0 |
| 命中本次训练片段中的连续 18 个汉字 | 0 | 0 | 0 | 0 |
| 四字片段平均重复率 | 0.07% | 40.96% | 0.00% | 2.94% |

**写作时需要取舍。** 微调版的四字片段平均重复率从初始的 40.96% 降到写作设置的 2.94%。《夜渡》第一题没有再循环问答，还让另一个提空笼的人出现。不过沈七一开口就说出了指定台词，几乎没有铺垫。换台词后，人物围绕“撑过四次”来回说，仍有语义打转。底座也会出错，第一题明明给了空鸟笼，写作版底座却写出了笼里的鸟。

默认写作设置下，逐字保留一次台词，微调版为 22/24，底座为 24/24。再要求前后各有至少 15 个汉字，分别为 17/24 和 23/24。如果创作时必须保留一字不差的台词，建议打开双稿对照并自行核对。偏好哪种叙述风格要看具体片段。

“原句一次”要求内容和标点完全相同，用中文双引号包裹，且原句没有再出现。位置检查只统计汉字。长度统计包括标点。“连续 18 字”在仅保留汉字后匹配，仅限本次训练片段，无法排除更短的复用、改写或其他来源。四字重复率先统计每份续稿中所有连续四个汉字的组合，同一组合从第二次出现起计入分子，以总窗口数为分母，最后对 24 题取平均。自动计数不能说明文学质量、原创性或长篇一致性。

[题目](../fiction/prompts.json) · [生成设置](../fiction/author.py) · [写作实录程序](../fiction/gallery.py) · [原始计算方法](../fiction/compare.py)

## 云端命令

使用有 CUDA 的独立云端运行时，预装与驱动兼容的 PyTorch。实际版本见[训练记录](training/fiction.json)。在免费 Colab 中可直接选择第一格的“重新训练”，无需手动运行以下命令。手动方式使用 Python 3.13，所在目录应有足够容量缓存底座。

```bash
git clone --branch v1.1.0 --depth 1 https://github.com/Chai1026/ai-delivery-lab.git
cd ai-delivery-lab
python -m pip install -r fiction/requirements.txt

# 载入已发布的 LoRA
python -m fiction.bundle fetch
python -m fiction --example ferry --compare
python -m fiction --example ferry-b --compare
python -m fiction --example ferry --compare --greedy
python -m fiction --opening '门前那盏白纸灯笼挂了三天，今早忽然换了一个姓。街坊都说昨夜没听见梯子响。' --line '你再看看灯里面。' --strength 0.55 --seed 17

# 重新生成留存损失、24 组原文与汇总。需要读取原书
python -m fiction.compare --adapter artifacts/fiction --out runs/published
python -m fiction.gallery --adapter artifacts/fiction --out runs/writing

# 在另一个空目录中从底座开始微调，不会接续已发布的 LoRA
python -m fiction.train --out runs/fresh
python -m fiction --adapter runs/fresh/fiction --example ferry --compare
python -m fiction.compare --adapter runs/fresh/fiction --out runs/fresh-comparison
```

代码检查无需下载权重和原文。在项目根目录运行 `python -m unittest discover -s tests` 和 `python notebooks/build_fiction.py --check`。这些检查会核对发布记录、题目与代码指纹。重新训练固定种子和抽样顺序，未强制全部算子采用确定性算法。

## English

**Dialogue-conditioned Chinese fiction writing.** Start the [Colab notebook](https://colab.research.google.com/github/Chai1026/ai-delivery-lab/blob/v1.1.0/notebooks/fiction.ipynb) on a free T4 if available. Run all three cells to compare two drafts. In the last cell, enter a Chinese opening and one required sentence. You can start a story, append a paragraph, replace the last paragraph or undo the last change. Copy the draft before disconnecting. Only the latest 380 characters are used for follow-up prompts.

One epoch of LoRA training uses 2,048 passages from five historical novels. A sixth book supplies 128 reference passages. All 24 prompts have paired outputs in [writing mode](examples/drafts.json) and [the initial greedy run](examples/fiction.json). Greedy decoding with full-strength LoRA repeatedly looped and reduced exact-line retention from 24 to 16 prompts. The default uses seeded sampling, restricts 6-token repeats in the continuation and scales LoRA to 0.55. Clear `creative` for the original settings. Literal dialogue checks and reference likelihood cannot measure storytelling quality. Historical attitudes, repetitions, anachronisms and inconsistencies can appear. Read the [model card](../fiction/MODEL_CARD.md) for limitations and credits.

All 96 outputs were reproduced using the released weights. A separate run retrained the adapter on the same T4 and checked the first prompt. See the [reproduction notes](retraining/README.md#fiction) and [verification record](retraining/fiction-verification.json).

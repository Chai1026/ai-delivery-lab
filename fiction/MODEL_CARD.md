# 伏笔续写 · Chinese fiction continuation

**Chai1026 · v1.1.0 · Apache-2.0**

[代码与可运行笔记本](https://github.com/Chai1026/ai-delivery-lab/tree/v1.1.0) · [训练方法和对照](https://github.com/Chai1026/ai-delivery-lab/blob/v1.1.0/docs/fiction.md)

把一段中文开头和一句指定台词交给模型，续写一个简短的场景。希望人物先有所行动，再说出原句，读者还能看到这句话带来的反应。适合试写旧时白话小说。现代题材、长篇设定和多章一致性尚不能保证。

This is a PEFT LoRA adapter for [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554), released by the Qwen team under Apache 2.0. Chai1026 adapted the query, key, value and output projections in each attention layer for dialogue-conditioned scene continuation. Code and runs were developed with assistance from Codex. The package contains only adapter weights, configuration, run metadata, credits and licensing. The base model must be obtained separately. See the accompanying Apache license.

## How to use

In a cloud GPU session, start with [the Colab notebook](https://colab.research.google.com/github/Chai1026/ai-delivery-lab/blob/v1.1.0/notebooks/fiction.ipynb). The project pins the base revision, chat template, system prompt and download fingerprints. In the last form, enter an opening of 18–400 characters and one line of 5–28 characters including final punctuation. Use at least 12 Chinese characters in the opening and four in the dialogue. The dialogue should end in a Chinese full stop, question mark or exclamation mark. Use only material you can share with the runtime. Select the comparison option to see the same input without the adapter. Disconnect and delete the runtime when finished.

## Source texts

All six original works are Qing-era Chinese novels. Each linked catalogue entry identifies its US public-domain status. Digitization credits follow the entries. Source revisions and checksums are recorded in the accompanying books.json. Consult the [Project Gutenberg permission page](https://www.gutenberg.org/policy/permission.html) and check the status of each edition in your jurisdiction before use. No raw books are distributed.

| Split | Author and title | Digital text credit |
| --- | --- | --- |
| Train | 李伯元 [官场现形记](https://www.gutenberg.org/ebooks/24138) | Liu Meng-Tien |
| Train | 刘鹗 [老残游记](https://www.gutenberg.org/ebooks/25124) | Yan Jyun Jhu |
| Train | 吴敬梓 [儒林外史](https://www.gutenberg.org/ebooks/24032) | Hoi Man Man |
| Train | 文康 [儿女英雄传](https://www.gutenberg.org/ebooks/25327) | Yow Rong Chen |
| Train | 李伯元 [文明小史](https://www.gutenberg.org/ebooks/25379) | Sandy Chen |
| Held out | 吴趼人 [九命奇冤](https://www.gutenberg.org/ebooks/25402) | Joana Leong |

The recipe obtains pinned transcriptions from [GITenberg](https://github.com/GITenberg), removes headers and notices, converts characters to simplified Chinese with [OpenCC](https://github.com/yichen0831/opencc-python), normalizes quotes and samples disjoint passages. Training uses 2,048 opening–line–continuation triples. Each target is an actual passage containing the requested line. Only continuation tokens and the end token receive loss. A different book provides 128 held-out passages. The upstream model may already have seen these books.

## Limitations

The fiction reflects its historical period and may contain stereotypes, dated language, transcription errors or harmful attitudes. Outputs can repeat phrases, miss the requested line, invent events or contradict earlier details. Review text, rights and suitability for your audience before reuse. No accuracy, originality or literary-quality guarantee is implied. The included run metadata and public comparison describe one experiment.

# Attribution and scope

This repository contains three personal prototypes by Chai1026. The procurement
scenarios, catalogue workflow and example business rules are simulated. No
customer documents or production data enter the training recipes. Code and
training runs were developed with assistance from Codex.

## Code and adapters

- New source code and the synthetic procurement generator are under the [MIT license](LICENSE).
- The amendment adapter fine-tunes [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306). The catalogue adapter fine-tunes [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203). Credit to the Qwen team. These two LoRA adapters are released under [Apache 2.0](docs/Apache-2.0.txt). Both modify attention through small trainable matrices. The image adapter also modifies the output of the visual merger.
- The search adapter adapts [BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5/tree/7999e1d3359715c523056ef9478215996d62a620) through low-rank attention updates. It is released under MIT. See [our MIT notice](LICENSE) and the [FlagEmbedding project's MIT notice](docs/BGE-MIT.txt).
- No base weights are redistributed. Each archive records the exact upstream revision. Each model and dataset remains subject to its own terms. These personal projects are not endorsed by the original authors or organisations.

## Amazon Berkeley Objects

Data and all ABO product photographs © Amazon.com. Credit for building the dataset,
archives and benchmarks goes to Matthieu Guillaumin, Thomas Dideriksen, Kenan Deng,
Himanshu Arora, Arnab Dhua, Xi (Brian) Zhang and Tomas Yago-Vicente (Amazon.com),
plus Jasmine Collins and Shubham Goel (UC Berkeley). See the
[original acknowledgements](https://amazon-berkeley-objects.s3.amazonaws.com/index.html).

- [Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html), [dataset paper](https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/static_html/ABO_CVPR2022.pdf) and [data license, CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Source archives are not included.
- Changes include selecting household items, normalising catalogue categories and colour labels into Chinese, filtering ambiguous labels, removing duplicate records and sampling a subset. Only thumbnail pixels and the instruction enter the visual model. They are resized and normalised by its processor. Catalogue metadata supplies training labels.
- Display photos, when present, are from the reserved subset, labelled with their ABO image IDs. Attribution and the CC BY 4.0 license follow them. No merchant review or conclusion about product quality is implied.
- Model outputs are suggestions. No submission, bid decision or listing is published by the software. Do not send unapproved documents or customer images to a hosted notebook.

## Chinese fiction

The [fiction adapter](fiction/MODEL_CARD.md) adapts the attention projections of
[Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)
by the Qwen team and is released under [Apache 2.0](docs/Apache-2.0.txt).
The [model card](fiction/MODEL_CARD.md#source-texts) identifies the six original
works, their digital transcribers and the Project Gutenberg catalogue entries.
See [edition fingerprints](fiction/books.json), the [GITenberg archives](https://github.com/GITenberg),
the [Project Gutenberg permission page](https://www.gutenberg.org/policy/permission.html)
and [OpenCC for Python](https://github.com/yichen0831/opencc-python).
The pipeline selects passages, normalises punctuation and converts traditional to simplified
characters in memory. The repository does not redistribute the source texts.
The 24 writing exercises are original prompts. Their paired responses are machine-generated
and may contain inaccurate, repetitive or dated content.

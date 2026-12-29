# 免费算力和数据

这套实验不依赖某一张显卡。用 CPU 可以完整跑两个基础项目。MiniLM 的补充实验在 GPU 上更合适。仓库附带的训练记录来自本地 Apple GPU（PyTorch MPS）和 CPU。下列平台是可选复跑环境，本次没有在这些云平台消耗 GPU 额度。

## 选环境

| 服务 | 使用方式 | 免费条件 |
| --- | --- | --- |
| [Google Colab](https://colab.research.google.com/) | 打开或上传 [reproduce.ipynb](../notebooks/reproduce.ipynb)，在运行时设置里选择 GPU | 免费层按可用资源动态分配，机型、连续时长、额度均不固定。见 [Colab FAQ](https://research.google.com/colaboratory/faq.html) |
| [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) | 导入同一个 Notebook，选择 GPU 加速器。下载公开资源需允许互联网访问 | 是否可选、剩余配额与排队情况取决于账号和当前供给。见 [GPU 使用说明](https://www.kaggle.com/docs/efficient-gpu-usage) |
| [魔搭 ModelScope Notebook](https://www.modelscope.cn/docs/notebook/intro) | 在 JupyterLab 中解压仓库，打开 notebooks 目录，或在终端按 README 运行 | [平台说明](https://www.modelscope.cn/posts/1409)提到绑定阿里云账号。[额度页](https://www.modelscope.cn/magicube/usage)列出新用户限时 GPU 资源，登录后以账号显示为准 |

只选择明确显示免费的实例。没有额度时用 CPU，或先下载报告做离线核算。完成后保存输出并停止云端运行时。当前任务无需长期服务、付费套餐或密钥。

## 在 Notebook 中重跑

1. 首先检查设备与资源。当环境里没有所需包时，用独立的 Python 3.12 环境按 [requirements-lora.txt](../requirements-lora.txt) 安装。已有可用 CUDA 版 PyTorch 的云环境可保留该版本，报告会记录实际版本。修改依赖后重启内核。
2. 如果能连通 GitHub，打开仓库中的 Notebook 即可定位代码。无法直接访问时，先上传完整项目 ZIP 并解压，让内核在项目根目录或 notebooks 目录启动。代码只依赖这个独立项目。
3. 先运行设备检查单元，确认输出的设备。只跑基础项目可设置 `WITH_LORA = False`。首次运行自动下载约 31 MB 数据，MiniLM 另需约 92 MB 文件。
4. 若云环境不允许联网，可在本地准备校验过的 `.cache/`，将目录复制到同版本项目中，在首个代码单元把 `OFFLINE` 改为 `True`。只上传公开缓存，不上传账号资料。
5. 全部运行完毕后，在 `.runs/notebook/` 中下载独立的 `review.html`、JSON 与逐条 CSV。不同 GPU、依赖和浮点精度可能带来小幅差异。保留本次的输出，不要覆盖仓库里的原始证据。

## 哪些东西可以下载

| 资源 | 作用 | 原始来源与许可 |
| --- | --- | --- |
| Fashion-MNIST | 60,000 张训练、10,000 张测试，28×28 灰度服饰图，共 10 类。训练只抽 24,000 张，验证另取 5,000 张 | [Zalando Research](https://github.com/zalandoresearch/fashion-mnist/tree/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion) · [MIT 许可](Fashion-MNIST-LICENSE.txt) |
| BANKING77 | 10,003 条英文训练请求、3,080 条官方测试请求、77 个标签 | [PolyAI 原始数据](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data) · [数据卡](https://huggingface.co/datasets/PolyAI/banking77) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| all-MiniLM-L6-v2 | 384 维文本编码器，用于冻结与低秩微调对照 | [模型卡](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [魔搭入口](https://modelscope.cn/models/sentence-transformers/all-MiniLM-L6-v2) · [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) |

[数据文件清单](../datasets.json)和[编码器清单](../minilm.json)记录了固定版本、下载地址与 SHA-256。最大一份服饰文件支持经核对的 TensorFlow 镜像。程序读取前校验缓存，只加载 safetensors 模型，禁用远程模型代码。仓库不保存语料原文、训练数据压缩包或模型权重。

### 引用与改动

- Han Xiao, Kashif Rasul, Roland Vollgraf. [Fashion-MNIST](https://arxiv.org/abs/1708.07747), 2017。示例图为灰度商品合成换底、偏移、局部遮除或同类替换，原始许可随附。
- Iñigo Casanueva et al. [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807), 2020。训练侧去重与拆分。逐条报告保留公开标签、样本序号、预测和分差，未附请求原文。
- Edward Hu et al. [LoRA](https://arxiv.org/abs/2106.09685)。本项目用 PyTorch 实现低秩增量，针对 MiniLM 的指定投影矩阵训练。

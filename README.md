# AI Delivery Lab · 模型评测与项目决策

**换背景后，商品还是原来那件吗？客服系统拿不准时，应该交给谁？** 这两个个人模拟项目用公开数据跑了训练和对照实验，保留了失败样例、阈值选择和复核记录。结果只适用于所列数据与实验条件。

[交付评审单](docs/decision.md) · [实验协议](docs/experiments.md) · [免费 GPU 与数据](docs/cloud.md) · [复跑 Notebook](notebooks/reproduce.ipynb) · [Open in Colab](https://colab.research.google.com/github/Chai1026/ai-delivery-lab/blob/main/notebooks/reproduce.ipynb)

**查看交互报告**　[下载项目 ZIP](https://github.com/Chai1026/ai-delivery-lab/archive/refs/heads/main.zip)，解压后用浏览器打开 [reports/review.html](reports/review.html)。可切换中英文、查看真实测试样例、拖动阈值和还原验证集选定的值。报告离线可用，无账号、密钥或服务器依赖。

## 01　商品图质检

客户希望只换背景。质检要同时发现错款、商品局部缺失和底色不符。实验从 Fashion-MNIST 取 10,000 张测试原图，每张分别构造一个合格编辑和三类缺陷。**每列分母都是 10,000**。

| 方法 | 合格图通过 | 错品误放 | 缺损误放 | 错色误放 |
| --- | ---: | ---: | ---: | ---: |
| 像素余弦 | 23.42% | 3.58% | 5.40% | 0.00% |
| 配对 CNN | 91.78% | 4.03% | 1.41% | 0.00% |

CNN 达到本次模拟验收目标，但比基线多放过 45 张同类替换图。下面的两条裤子就被模型错判为同一件。建议先用模型安排复核顺序，继续由人确认商品身份。错色由独立的像素规则检查。

![同类商品替换被高分放行的实际错例，以及阈值控制器](docs/vision.png)

[样本构造](lab/fixtures.py) · [CNN 训练](lab/vision.py) · [结果与曲线](reports/vision.json) · [逐条分数](reports/vision_scores.csv)

这项研究使用灰度服饰图和纯色背景。实验未调用 FLUX，也未使用任何公司图片或统计真实电商出图可用率。

## 02　工单分流与 LoRA 评审

在 BANKING77 的 3,080 条英文测试工单上比较四种方案。验证集选阈值，自动分流部分的正确率目标为 95%，覆盖目标为 30%。低于阈值的工单留给人工。

| 方法 | 全量准确率 | 自动分流 | 自动部分正确率 | 错分 | 人工复核 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF 质心 | 81.10% | 1,771 | 95.65% | 77 | 1,309 |
| 线性 SVM | 90.32% | 2,781 | 95.29% | 131 | 299 |
| 冻结 MiniLM，只训分类头 | 91.40% | 2,801 | 95.18% | 135 | 279 |
| MiniLM + LoRA | 91.59% | 2,913 | 94.58% | 158 | 167 |

LoRA 让全量分类多答对 6 条，自动分流的正确率却低于验收线。建议暂缓切换，优先试用 SVM 推荐队列、人工确认。它比质心方案少复核 1,010 条，多错分 54 条。一次返工相当于约 18.7 次复核时，两者的估算成本相同。[成本假设与回退条件](docs/decision.md)

![冻结编码器和 LoRA 的复核量、错分与可调整阈值](docs/routing.png)

[基础分类](lab/routing.py) · [低秩微调](lab/lora.py) · [阈值规则](lab/metrics.py) · [模型对照](reports/lora.json) · [各队列统计](reports/queues.csv)

## 在本地复核

下载完整仓库并进入根目录。仅检查报告时只需 Python 3.10 或更新版本，无需额外依赖。脚本从 CSV 独立计算 140,280 个分数对应的阈值和主要指标。

```sh
python -m lab.check
```

重新训练建议用 Python 3.12。先建立独立环境。以下命令适用于 macOS 和 Linux。在 Windows 下用 `.venv\Scripts\activate` 激活。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lora.txt
python -m unittest discover -s tests
python -m lab.run --device auto
python -m lab.lora --device auto
python -m lab.check .runs
python -m lab.render .runs
```

- `lab.run` 执行两项基础实验。只做一项可加 `--task vision` 或 `--task routing`。不做 MiniLM 对照时，可只装 [基础依赖](requirements.txt)，跳过 `lab.lora`，使用新的输出目录。
- `lab.lora` 在相同划分上跑冻结与微调对照。只加载经过哈希校验的 safetensors 文件，训练数据和模型缓存在 `.cache/`。重跑可加 `--offline`。
- 训练命令默认依次选择 CUDA、MPS、CPU。可指定 `--device cpu`。新结果在 `.runs/`，原始记录在 `reports/`。打开 `.runs/review.html` 即可对照。计算后端和依赖版本不同，结果可能有小幅变化。

## English summary

Two simulated delivery reviews with real offline measurements. The image verifier caught most controlled defects but missed 403 of 10,000 same-category swaps. In ticket routing, LoRA improved forced classification while falling short of the selective accuracy target. The [bilingual dashboard](reports/review.html) runs locally after download. Use `python -m lab.check` to audit the fixed results without installing ML packages.

## 复现与署名

本地使用 PyTorch MPS 与 CPU，云端资源只作为可选复跑入口。代码实现、实验运行和复核使用了 Codex 辅助。两项均为个人练习，没有客户部署或线上业绩。原数据、模型来源和许可见[数据说明](docs/cloud.md)。

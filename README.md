# Qwen3 医疗助手微调项目 | Qwen3 Medical Assistant Fine-tuning

[![](https://raw.githubusercontent.com/SwanHubX/assets/main/badge1.svg)](https://swanlab.cn/@love/qwen3-sft-medical/runs/meja5ahy/chart)

> A Chinese medical consultation assistant fine-tuned from **Qwen3-0.6B** with **R1-style reasoning**. Trained on 45,000+ medical dialogues, the model generates explicit reasoning chains before answering. Optimized for consumer GPUs (12GB VRAM).

**English Overview** | [中文详细内容](#项目简介)

---

## Project Overview (EN)

- **Base Model:** [Qwen3-0.6B](https://modelscope.cn/models/Qwen/Qwen3-0.6B/summary)
- **Dataset:** [delicate_medical_r1_data](https://modelscope.cn/datasets/krisfu/delicate_medical_r1_data) (45,000+ Chinese medical dialogues)
- **Fine-tuning Method:** Full-parameter Fine-tuning
- **Hardware:** 12GB VRAM (batch_size=1, gradient_accumulation=4, bf16 mixed precision, gradient checkpointing)
- **Training Monitor:** [SwanLab](https://swanlab.cn/@love/qwen3-sft-medical/runs/meja5ahy/chart)

### Key Features
- **R1 Reasoning Style:** Model outputs reasoning chain (`嗯，用户询问的是...`) before final answer
- **12GB VRAM Friendly:** Optimized with gradient accumulation, bf16 mixed precision, and gradient checkpointing
- **Early Stopping:** Automatically selects the best checkpoint based on validation loss
- **Anti-repetition:** Uses `repetition_penalty` and `no_repeat_ngram` to avoid loops
- **Lifecycle Coverage:** 16 sample questions spanning pediatrics to geriatrics, integrating both TCM and Western medicine

### Quick Start
```bash
pip install -r requirements.txt
python src/data.py
python src/download_model.py
python src/train.py
python src/inference.py
```

---

## 项目简介

本项目基于 **Qwen3-0.6B** 大语言模型，使用 **45,000+** 条中文医学对话数据进行指令微调，训练出一个具备 **R1 推理风格** 的医疗助手。模型能先输出思考过程，再给出专业回答。

---

## 核心特性
- **思考链推理**：模型会先输出类似于 `嗯，用户询问的是...` 的推理链，再给出最终答案，模拟人类医生的诊断思路。
- **12G 显存可训**：使用梯度累积、bf16 混合精度、梯度检查点等技术，在消费级 GPU 上稳定微调。
- **早停机制**：自动选择验证集上损失最低的检查点，防止过拟合。
- **防重复生成**：使用 `repetition_penalty` 和 `no_repeat_ngram` 策略，确保回答流畅、不啰嗦。
- **全生命周期覆盖**：示例问题集涵盖少年到老年的中西医咨询场景，验证模型的多面能力。

---

## 项目结构
```plaintext
├── src/                       # 源代码
│   ├── data.py                # 在线下载数据集 → 输出到 data/
│   ├── download_model.py      # 下载 Qwen3-0.6B 模型 → 输出到 models/
│   ├── train.py               # 全参数微调脚本
│   ├── inference.py           # 批量推理脚本
│   └── chat.py                # 交互式对话界面
├── data/                      # 数据
│   ├── sample_questions.json  # 示例问题集（16个问题）
│   ├── train.jsonl            # 训练集（需运行 src/data.py 生成）
│   └── val.jsonl              # 验证集（需运行 src/data.py 生成）
├── models/                    # 下载的模型（不上传）
├── output/                    # 训练输出/检查点（不上传）
├── requirements.txt           # 依赖包列表
└── README.md                  # 项目说明
```

> 所有脚本用相对自身位置定位 `data/` 和 `models/`，从项目根目录运行即可。

---

## 快速开始

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 下载数据集
```bash
python src/data.py
```

### 3. 下载预训练模型
从 ModelScope 下载 Qwen3-0.6B 到本地 `./models/` 目录。
```bash
python src/download_model.py
```

### 4. 全参数微调
```bash
python src/train.py
```

### 训练参数说明
| 参数 | 值 | 说明 |
| :--- | :--- | :--- |
| 基座模型 | Qwen3-0.6B | 6亿参数，适合消费级 GPU |
| 训练数据 | ~45,000 条 | 中文医学对话 |
| 序列长度 | 1024 token | 适配 12G 显存，平衡思考链完整性与效率 |
| 批次大小 | 1 × 4 累积 | 等效 batch=4 |
| 学习率 | 1e-4 | 余弦退火调度 |
| 训练轮数 | 3 + 早停 | 耐心值=3，自动停止无效训练 |
| 显存占用 | ~10-11 GB | bf16 混合精度 + 梯度检查点 |

### 5. 对话测试
```bash
# 交互式对话
python src/chat.py

# 批量测试（使用 sample_questions.json）
python src/inference.py
```

---

## 核心设计：Labels 掩码机制
训练时，`labels` 中 prompt 部分全部设为 `-100`（忽略损失），只有回答部分参与损失计算：
```python
labels = [-100] * len(instruction["input_ids"]) + response["input_ids"]
```
这确保模型只学习如何生成回答，而不学习如何“背”用户的问题。

---

## 数据流图
项目的完整数据处理与训练流程如下图所示：

![数据流图1](https://imgchr.com/i/pmNnHSI)
![数据流图2](https://imgchr.com/i/pmNuFXV)
![数据流图3](https://imgchr.com/i/pmNui60)
![数据流图4](https://imgchr.com/i/pmNuAmT)

---

## 推理示例
```
用户: 医生，我最近被诊断为糖尿病，听说碳水化合物的选择很重要...

助手:
嗯，用户询问糖尿病患者的碳水化合物选择，我需要从营养学角度给出建议...
对于糖尿病患者，建议选择低血糖指数的碳水化合物，如全谷物、豆类...
```

---

## 注意事项
- 本项目仅供学习研究，**不能替代专业医疗诊断**。
- 模型基于训练数据，存在知识局限性，回答仅供参考。
- 紧急情况请立即就医。

---

## 相关工具
- [SwanLab](https://github.com/SwanHubX/SwanLab)：开源、现代化的深度学习实验跟踪与可视化平台
- [Transformers](https://github.com/huggingface/transformers)：HuggingFace 预训练模型库
- [PEFT](https://github.com/huggingface/peft)：大语言模型参数高效微调库

---

## 个人学习心得
通过本项目，我掌握了：
1. 大语言模型指令微调的完整流程
2. HuggingFace Trainer 的高级用法（早停、最佳模型保存）
3. 显存优化技巧（梯度累积、梯度检查点、bf16）
4. 从数据准备到模型部署的全链路实践
5. 使用 SwanLab 进行训练监控与可视化分析

<!-- RELATED-PROJECTS-BLOCK -->

---

## 相关项目

- **strata-inference-tuning** — 训练完之后的推理部署与性能调优
- **embroidery-agent** — 微调模型落地为企业客服 Agent 的完整案例
- [个人主页与项目索引](https://github.com/HYRX-TG/HYRX-TG) · [技术博客](https://hyrx-tg.github.io/)

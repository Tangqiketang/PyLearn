# LLM LoRA/QLoRA 跨平台学习脚手架 — 设计文档

## 目标
在 Mac (Apple Silicon, 48GB) 和 4090 服务器上用**同一套代码**学习大模型指令微调流程（LoRA / QLoRA）。Mac 用 1.5B 小模型快速跑通流程与概念，4090 同代码换 7B + 打开 4-bit 开关即为 QLoRA。

## 硬约束
- Mac MPS **不支持 float64**，且 **bitsandbytes 4-bit 仅 CUDA**。故 Mac 只能跑纯 LoRA（fp16 base），4-bit QLoRA 仅 4090 可用。
- 统一用 PyTorch + Transformers Trainer + PEFT + accelerate（不引入 MLX），保证 Mac 学到的配置可一字不改迁移到 4090。

## 文件结构
```
23.深度学习/pytorch/6.LLM-QLoRA/
├── README.md              # 中文跑通步骤 + 概念解释 + Mac↔4090 切换
├── train.py               # 配置区 + 平台探测 + Trainer/PEFT 训练
├── infer.py               # adapter 加载(可选 merge) + 推理对比
├── data/instructions.jsonl# 自造极简指令数据集(40 条, ChatML 友好)
└── .gitignore             # outputs/、模型缓存
```

## 平台开关（train.py 配置区，由 resolve_platform() 派生）
| 字段 | CUDA(4090) | MPS(Mac) | CPU |
|---|---|---|---|
| dtype | bf16 | fp16 | fp32 |
| use_4bit(QLoRA) | True | False | False |
| per_device_batch | 8 | 1 | 1 |
| grad_accum | 4 | 16 | 16 |
| attn_implementation | sdpa | sdpa | sdpa |
| gradient_checkpointing | True | True | True |
| pin_memory | True | False | False |
| Trainer bf16 | True | False | False |

MPS 不开 Trainer AMP（行为不稳），靠模型以 fp16 加载直接训练；CUDA 用 bf16。sdpa 注意力跨平台通吃（不依赖 FlashAttention2）。

## 数据流
JSONL → datasets.load_dataset("json") → map(tokenize)：用 tokenizer.apply_chat_template 拼 ChatML → 构造 labels，**prompt 部分置 -100 不参与 loss**（只学 assistant 回答）→ DataCollatorForSeq2Seq 动态 pad。

## LoRA / 训练默认
- LoraConfig: r=8, alpha=32, dropout=0.05, target=["q_proj","v_proj"]
- TrainingArguments: epochs=3, lr=2e-4, cosine, warmup_ratio=0.03, logging_steps=5, save per epoch
- 模型默认 Qwen/Qwen2.5-1.5B(Mac) / Qwen/Qwen2.5-7B(4090)，单字符串可换 Qwen3。

## 依赖
根 pyproject 的 `dl` 组加 `peft`、`accelerate`（复用已有 torch/transformers/datasets）。`bitsandbytes` 不入库（Mac 装失败）；train.py 用 `try import` 保护，CUDA 且可用才启用 4-bit；README 注明 4090 用 `uv run --with bitsandbytes`。

## 验证（验证驱动）
1. resolve_platform() 在 Mac 返回 mps，dtype/4bit/batch 开关正确。
2. JSONL 加载 + ChatML 拼接：打印一条样本核对。
3. tokenizer/模型 import 与 LoRA 注入（print_trainable_parameters）无误。
4. 完整 1-2 epoch 训练 loss 下降 + infer 对比：由用户在 Mac 执行（下 ~3GB 模型），给确切命令。

## YAGNI（明确不做）
- 不做多卡 DDP/FSDP 配置（阶段3 再加，accelerate 已预留）。
- 不做 wandb/tensorboard（report_to="none"）。
- 不做 MLX 分支。

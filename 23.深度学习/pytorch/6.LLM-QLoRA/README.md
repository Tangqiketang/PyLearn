# 6. LLM LoRA / QLoRA 微调（Mac ↔ 4090 同一套代码）

用 Qwen 系列学习大模型指令微调：Mac 上用 1.5B 快速跑通流程，4090 上同代码换 7B + 打开 4-bit 开关即 QLoRA。

## 为什么这样设计

- **Mac(MPS) 不支持 bitsandbytes 4-bit**，所以 Mac 跑**纯 LoRA**（fp16）；4-bit QLoRA 只能在 4090 上完整体验。
- 统一用 PyTorch + Transformers `Trainer` + PEFT + accelerate，**不引入 MLX**：Mac 上学到的配置可一字不改迁移到 4090。

## 平台自动分支（由 `train.py: resolve_platform()` 派生）

| | CUDA(4090) | MPS(Mac) | CPU |
|---|---|---|---|
| dtype | bf16 | fp16 | fp32 |
| 4-bit(QLoRA) | ✅ | ❌（退化为纯 LoRA） | ❌ |
| per_device_batch | 8 | 1 | 1 |
| grad_accumulation | 4 | 16 | 16 |
| attn_implementation | sdpa | sdpa | sdpa |
| Trainer AMP | bf16 | 不开 | 不开 |

## 跑通步骤

依赖在根仓库的 `dl` 组（已含 torch/transformers/datasets，新增 peft/accelerate）：

```bash
cd <仓库根>                       # /Users/wangmin/Developer/github/py/PyLearn
uv sync --group dl                # 安装依赖
```

**Mac 训练（1.5B）：**
```bash
uv run --group dl python 23.深度学习/pytorch/6.LLM-QLoRA/train.py
```

**4090 训练（7B + 真 QLoRA）：**
```bash
# 1) 把 train.py 顶部 Config.model_name 改为 Qwen/Qwen2.5-7B-Instruct
# 2) bitsandbytes 不在 dl 组（Mac 装不上），用 --with 临时引入
uv run --group dl --with bitsandbytes python 23.深度学习/pytorch/6.LLM-QLoRA/train.py
```

**推理对比（base vs 微调后）：**
```bash
uv run --group dl python 23.深度学习/pytorch/6.LLM-QLoRA/infer.py
# 加 --merge 把 adapter 合并进 base（部署时常用）
```

## 概念速记

- **LoRA**：冻结原模型，只在选定层旁注入一对低秩矩阵 A·B（秩 r 很小），只训练它们。参数量常 <1%，效果接近全参微调。
- **QLoRA** = 4-bit 量化 base + LoRA。把冻结的 base 压成 NF4 4-bit，显存骤降（7B 从 ~14GB 降到 ~5GB），再把 LoRA 适配器加在上面训练。
- **labels mask**：训练时把 prompt 部分的 label 置 `-100`，loss 只对 assistant 的回答计算 —— 模型学的是"怎么回答"，不是"背问题"。
- **adapter merge**：推理时可把 LoRA 权重合并回 base（`merge_and_unload`），得到一个独立模型便于部署。

## 验证标准

- 训练日志 `trainable params` 远小于 `all params`（通常 <1%）；
- loss 随 step 下降；
- `infer.py` 对比微调前后，回答风格应更贴近 `data/instructions.jsonl`（简洁、要点化）。

## 数据

`data/instructions.jsonl` 是 40 条自造中文指令（问答/改写/翻译/代码/数学）。数据量刻意很小，目的是**快速跑通流程**，不追求效果；想看更明显效果可扩充到几百条或换领域数据。

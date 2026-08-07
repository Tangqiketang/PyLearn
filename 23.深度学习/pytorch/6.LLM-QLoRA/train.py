"""LoRA / QLoRA 指令微调 —— Mac 与 4090 同一套代码。

Mac(Apple Silicon): fp16 + 纯 LoRA（MPS 不支持 bitsandbytes 4-bit）
4090(CUDA):         bf16 + QLoRA（4-bit 量化 base + LoRA）

平台相关开关全部由 resolve_platform() 自动派生，改 model_name 即可切换模型/平台。
"""
import os
from dataclasses import dataclass

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# 以脚本所在目录为基准，任意 cwd 运行都能找到 data/outputs
BASE = os.path.dirname(os.path.abspath(__file__))


# ============ 配置区（学习时主要改这里） ============
@dataclass
class Config:
    # 基座模型：Mac 用 1.5B 快速跑通；4090 换 7B；想试 Qwen3 改这里即可
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    data_path: str = os.path.join(BASE, "data", "instructions.jsonl")
    output_dir: str = os.path.join(BASE, "outputs")

    # 训练超参
    epochs: int = 3
    lr: float = 2e-4
    max_len: int = 512

    # LoRA 超参：经验上 lora_alpha ≈ 2 * lora_r
    lora_r: int = 8
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    # 只对注意力的投影矩阵注入低秩适配器（最常见、最省显存的选择）
    target_modules: tuple = ("q_proj", "v_proj")


def resolve_platform() -> str:
    """三段式设备探测：CUDA(4090) → MPS(Mac) → CPU。"""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def platform_settings(platform: str) -> dict:
    """根据平台派生所有平台相关开关 —— 这是'兼容两端'的核心。"""
    settings = {
        "cuda": dict(dtype=torch.bfloat16, use_4bit=True,  batch=8, accum=4,  pin=True,  trainer_bf16=True),
        "mps":  dict(dtype=torch.float16,   use_4bit=False, batch=1, accum=16, pin=False, trainer_bf16=False),
        "cpu":  dict(dtype=torch.float32,   use_4bit=False, batch=1, accum=16, pin=False, trainer_bf16=False),
    }[platform]
    # bitsandbytes 4-bit 仅 CUDA：没装库就退化成纯 LoRA（不影响其余流程）
    if settings["use_4bit"]:
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            print("[warn] 未安装 bitsandbytes，本次退化为纯 LoRA（不量化 base）。")
            settings["use_4bit"] = False
    return settings


def build_dataset(tok, cfg: Config):
    """加载 JSONL 并转成 ChatML token 序列，labels 只对 assistant 回答算 loss。"""
    ds = load_dataset("json", data_files=cfg.data_path, split="train")

    def tokenize(example):
        prompt = example["instruction"]
        if example.get("input"):
            prompt += "\n" + example["input"]
        # 完整对话（user + assistant），add_generation_prompt=False 表示 assistant 已答完
        full_text = tok.apply_chat_template(
            [{"role": "user", "content": prompt},
             {"role": "assistant", "content": example["output"]}],
            tokenize=False, add_generation_prompt=False,
        )
        # 仅到 user 结束的部分，用于确定 prompt 边界，在 labels 里 mask 掉
        prompt_text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True,
        )
        full_ids = tok(full_text, truncation=True, max_length=cfg.max_len)["input_ids"]
        prompt_ids = tok(prompt_text, truncation=True, max_length=cfg.max_len)["input_ids"]
        # prompt 部分 -100 不算 loss，只对 assistant 回答学
        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
        labels = labels[:len(full_ids)]
        return {"input_ids": full_ids, "labels": labels, "attention_mask": [1] * len(full_ids)}

    return ds.map(tokenize, remove_columns=ds.column_names)


def main():
    cfg = Config()
    platform = resolve_platform()
    s = platform_settings(platform)
    print(f"[platform] {platform} | dtype={s['dtype']} | use_4bit={s['use_4bit']} "
          f"| batch={s['batch']} x accum={s['accum']}")

    tok = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # 4-bit 量化配置（仅 CUDA）；MPS/CPU 走普通 dtype 加载
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=s["dtype"], bnb_4bit_use_double_quant=True,
    ) if s["use_4bit"] else None

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name, quantization_config=bnb, torch_dtype=s["dtype"],
        attn_implementation="sdpa", trust_remote_code=True,
    )
    model.config.use_cache = False  # gradient checkpointing 要求关掉 KV cache

    if s["use_4bit"]:
        model = prepare_model_for_kbit_training(model)  # 量化模型训练前稳定化
        model.enable_input_require_grads()              # 让梯度能流入量化层

    # 注入 LoRA：冻结原模型，只训练极少量低秩参数
    model = get_peft_model(model, LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        target_modules=cfg.target_modules, task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()  # 教学点：可看到只训练了不到 1% 的参数

    ds = build_dataset(tok, cfg)
    collator = DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100)

    args = TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=s["batch"],
        gradient_accumulation_steps=s["accum"],
        learning_rate=cfg.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=5,
        save_strategy="epoch",
        gradient_checkpointing=True,
        bf16=s["trainer_bf16"],   # CUDA 开 bf16；MPS 不开 AMP，靠 fp16 加载直接训
        fp16=False,
        dataloader_pin_memory=s["pin"],
        report_to="none",
    )

    trainer = Trainer(model=model, args=args, train_dataset=ds, data_collator=collator)
    trainer.train()

    adapter_dir = os.path.join(cfg.output_dir, "lora_adapter")
    model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)
    print(f"[done] LoRA adapter 已保存到 {adapter_dir}")


if __name__ == "__main__":
    main()

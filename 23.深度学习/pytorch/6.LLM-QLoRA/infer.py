"""加载微调后的 LoRA adapter 做推理，对比 base 与微调后的输出。

在仓库根目录运行：
    uv run --group dl python 23.深度学习/pytorch/6.LLM-QLoRA/infer.py
    uv run --group dl python 23.深度学习/pytorch/6.LLM-QLoRA/infer.py --merge
"""
import argparse
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_ADAPTER = os.path.join(BASE, "outputs", "lora_adapter")
PROMPTS = [
    "用一句话解释什么是梯度下降",
    "Python 里怎么反转一个列表？",
    "把这句话改得更简洁：由于天气的原因会议推迟了。",
]


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def generate(model, tok, prompt: str, device, max_new_tokens: int = 128) -> str:
    text = tok.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
    )
    inputs = tok(text, return_tensors="pt").to(device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tok.pad_token_id)
    # 只解码新生成内容（去掉 prompt 部分）
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=DEFAULT_ADAPTER)
    ap.add_argument("--merge", action="store_true", help="把 adapter 合并进 base 再推理（部署常用）")
    args = ap.parse_args()

    device = pick_device()
    dtype = torch.float16 if device.type == "mps" else torch.bfloat16

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, attn_implementation="sdpa", trust_remote_code=True,
    ).to(device)

    print("=" * 60)
    print("[base 模型]")
    for p in PROMPTS:
        print(f"Q: {p}\nA: {generate(base, tok, p, device)}\n")

    # 挂载 LoRA adapter（不改动 base 权重，按需切换/合并）
    tuned = PeftModel.from_pretrained(base, args.adapter)
    if args.merge:
        tuned = tuned.merge_and_unload()  # 合并后可脱离 peft 独立部署
        print("[已把 adapter merge 进 base]")
    print("=" * 60)
    print("[微调后模型]")
    for p in PROMPTS:
        print(f"Q: {p}\nA: {generate(tuned, tok, p, device)}\n")


if __name__ == "__main__":
    main()

"""General-ability check: does the triage adapter cost the model what it could do before?

Scores a model (optionally with an adapter) on a seeded sample of MMLU (multiple choice, answered with one letter)
and GSM8K (grade-school math, the last number of the reply), greedy, in the Halo image.

    python bountyforge_triage/general_check.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
        [--adapter <path or hub id>] --out /tmp/general.json [--mmlu 500] [--gsm8k 200] [--seed 0]
"""

import argparse
import json
import random
import re
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForImageTextToText, AutoTokenizer

LETTERS = "ABCD"


def _generate(model, tokenizer, prompts: list[list[dict]], max_new_tokens: int, batch_size: int) -> list[str]:
    replies = []
    for i in range(0, len(prompts), batch_size):
        texts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in prompts[i : i + batch_size]]
        enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        replies += tokenizer.batch_decode(out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
    return replies


def mmlu(model, tokenizer, n: int, rng: random.Random, batch_size: int) -> dict:
    rows = list(load_dataset("cais/mmlu", "all", split="test"))
    rows = rng.sample(rows, n)
    prompts = [
        [{"role": "user", "content": f"{r['question']}\n\n" + "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(r["choices"]))
          + "\n\nAnswer with the letter of the correct option only."}]
        for r in rows
    ]
    replies = _generate(model, tokenizer, prompts, 8, batch_size)
    picked = [next((ch for ch in reply.strip().upper() if ch in LETTERS), None) for reply in replies]
    correct = sum(p == LETTERS[r["answer"]] for p, r in zip(picked, rows))
    return {"n": n, "accuracy": correct / n, "unparsed": sum(p is None for p in picked)}


def gsm8k(model, tokenizer, n: int, rng: random.Random, batch_size: int) -> dict:
    rows = rng.sample(list(load_dataset("openai/gsm8k", "main", split="test")), n)
    prompts = [[{"role": "user", "content": r["question"] + "\n\nSolve it step by step, then give the final answer as a number on the last line."}]
               for r in rows]
    replies = _generate(model, tokenizer, prompts, 384, batch_size)

    def last_number(text: str) -> str | None:
        nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
        return nums[-1].replace(",", "").rstrip(".") if nums else None

    gold = [r["answer"].split("####")[-1].strip().replace(",", "") for r in rows]
    correct = sum(last_number(reply) == g for reply, g in zip(replies, gold))
    return {"n": n, "accuracy": correct / n}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default="")
    parser.add_argument("--mmlu", type=int, default=500)
    parser.add_argument("--gsm8k", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    if args.adapter:
        from peft import PeftModel  # noqa: PLC0415  (only needed with an adapter)

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    started = time.time()
    result = {
        "model": args.model,
        "adapter": args.adapter or None,
        "seed": args.seed,
        # Each benchmark draws its own sample with the same seed, so base and adapter see identical questions.
        "mmlu": mmlu(model, tokenizer, args.mmlu, random.Random(args.seed), args.batch_size),
        "gsm8k": gsm8k(model, tokenizer, args.gsm8k, random.Random(args.seed), args.batch_size),
    }
    result["seconds"] = round(time.time() - started, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(f"MMLU {result['mmlu']['accuracy']:.3f} (n={args.mmlu})  GSM8K {result['gsm8k']['accuracy']:.3f} (n={args.gsm8k})")


if __name__ == "__main__":
    main()

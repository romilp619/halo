"""Score a model on the BountyForge triage eval: one command for the base model and for the fine-tuned one.

Runs in the Halo image (transformers + PEFT, one GPU). Decoding is greedy; --seed fixes everything else.

    python bountyforge_triage/evaluate.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
        --data <test.jsonl or hub dataset id> [--adapter <path or hub id>] --out /tmp/eval.json
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import rule_baseline, score  # noqa: E402
from prompt import messages, parse_label  # noqa: E402


def load_rows(data: str, split: str) -> list[dict]:
    path = Path(data)
    if path.exists():
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    from datasets import load_dataset  # noqa: PLC0415  (only needed for a Hub dataset)

    return list(load_dataset(data, split=split))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default="")
    parser.add_argument("--data", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rows = load_rows(args.data, args.split)
    if args.limit:
        rows = rows[: args.limit]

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
    replies = []
    for i in range(0, len(rows), args.batch_size):
        batch = rows[i : i + args.batch_size]
        prompts = [tokenizer.apply_chat_template(messages(r), tokenize=False, add_generation_prompt=True) for r in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        replies += tokenizer.batch_decode(out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        print(f"{min(i + args.batch_size, len(rows))}/{len(rows)}", flush=True)

    gold = [r["label"] for r in rows]
    pred = [parse_label(t) for t in replies]
    result = {
        "model": args.model,
        "adapter": args.adapter or None,
        "data": args.data,
        "seed": args.seed,
        "seconds": round(time.time() - started, 1),
        "model_scores": score(gold, pred),
        "rule_baseline_scores": score(gold, [rule_baseline(r) for r in rows]),
        "predictions": [{"id": r["id"], "gold": g, "pred": p, "reply": t} for r, g, p, t in zip(rows, gold, pred, replies)],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    m, b = result["model_scores"], result["rule_baseline_scores"]
    print(f"model: accuracy {m['accuracy']:.3f}  macro-F1 {m['macro_f1']:.3f}  real recall {m['real_secret_recall']:.3f}  "
          f"noise removed {m['noise_removed']:.3f}  unparsed {m['unparsed']}")
    print(f"rules: accuracy {b['accuracy']:.3f}  macro-F1 {b['macro_f1']:.3f}  real recall {b['real_secret_recall']:.3f}  "
          f"noise removed {b['noise_removed']:.3f}")


if __name__ == "__main__":
    main()

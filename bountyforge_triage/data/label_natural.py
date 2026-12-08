"""Label the natural findings with three independent model families and keep the majority label.

Nebius Token Factory (DeepSeek), Baseten (GLM) and Meta's Model API (Muse Spark) each label every row. A row keeps
the label at least two of them give; `agreement` records whether all three agreed. Rows with no majority are left
out of the dataset.

    python label_natural.py --raw <data dir>/raw.jsonl --out <data dir>/natural_labels.jsonl
"""

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from api_models import chat  # noqa: E402
from prompt import parse_label, parse_reason  # noqa: E402

LABELLERS = {
    "nebius": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "baseten": "zai-org/GLM-5.3",
    "meta": "muse-spark-1.3",
}


def label_one(row: dict) -> dict:
    replies = {p: chat(p, model, row) for p, model in LABELLERS.items()}
    labels = {p: parse_label(text) for p, text in replies.items()}
    votes = Counter(label for label in labels.values() if label)
    top, count = votes.most_common(1)[0] if votes else (None, 0)
    label = top if count >= 2 else None
    first = next((p for p in LABELLERS if labels[p] == label), None)
    return {
        "id": row["id"],
        "labels": labels,
        "reasons": {p: parse_reason(text) for p, text in replies.items()},
        "label": label,
        "agreement": "unanimous" if count == len(LABELLERS) else "majority" if label else "none",
        "reason": parse_reason(replies[first]) if first else "",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="label only the first N natural rows (0 = all)")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.raw.read_text().splitlines()]
    natural = [r for r in rows if r["source"] == "natural"]
    done = set()
    if args.out.exists():
        done = {json.loads(line)["id"] for line in args.out.read_text().splitlines() if line.strip()}
    todo = [r for r in natural if r["id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(natural)} natural rows, {len(done)} labelled, {len(todo)} to go")

    agreed = 0
    with args.out.open("a") as out, ThreadPoolExecutor(args.workers) as pool:
        for i, result in enumerate(pool.map(label_one, todo), 1):
            out.write(json.dumps(result) + "\n")
            agreed += result["label"] is not None
            if i % 100 == 0:
                out.flush()
                print(f"{i}/{len(todo)} labelled, {agreed} agreed")
    print(f"done: {agreed}/{len(todo)} agreed")


if __name__ == "__main__":
    main()

"""Score a hosted model (OpenRouter, Mistral, Nebius, Baseten, Meta) on the same triage eval as evaluate.py.

    python bountyforge_triage/evaluate_api.py --provider mistral --model mistral-large-latest \
        --data <test.jsonl> --out results/mistral-large.json
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from api_models import PROVIDERS, chat  # noqa: E402
from metrics import rule_baseline, score  # noqa: E402
from prompt import parse_label  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--provider", choices=sorted(PROVIDERS), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    started = time.time()
    replies = []
    with ThreadPoolExecutor(args.workers) as pool:
        for reply in pool.map(lambda r: chat(args.provider, args.model, r), rows):
            replies.append(reply)
            if len(replies) % 200 == 0:
                print(f"{len(replies)}/{len(rows)}", flush=True)

    gold = [r["label"] for r in rows]
    pred = [parse_label(t) for t in replies]
    result = {
        "provider": args.provider,
        "model": args.model,
        "data": str(args.data),
        "seconds": round(time.time() - started, 1),
        "model_scores": score(gold, pred),
        "rule_baseline_scores": score(gold, [rule_baseline(r) for r in rows]),
        "predictions": [{"id": r["id"], "gold": g, "pred": p, "reply": t} for r, g, p, t in zip(rows, gold, pred, replies)],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    m = result["model_scores"]
    print(f"{args.provider}/{args.model}: accuracy {m['accuracy']:.3f}  macro-F1 {m['macro_f1']:.3f}  "
          f"real recall {m['real_secret_recall']:.3f}  noise removed {m['noise_removed']:.3f}  unparsed {m['unparsed']}  "
          f"errors {sum(t.startswith('error:') for t in replies)}")


if __name__ == "__main__":
    main()

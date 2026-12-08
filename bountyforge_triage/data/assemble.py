"""Assemble the published dataset from raw.jsonl and natural_labels.jsonl.

Writes `<split>.jsonl`: one finding per row with its label and reason, and the same row as chat `messages`
for Halo SFT. Natural and live rows labelled real_secret are left out of it: a working key found in public code is
reported to its owner, not republished. They go to `withheld_<split>.jsonl`, which stays local and only scores
recall on real leaks. Test and val rows that nearly duplicate a training row are dropped.

    python assemble.py --data <data dir>
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from prompt import answer, messages  # noqa: E402

NEAR_DUP_JACCARD = 0.7
SHINGLE = 5


def _shingles(text: str) -> set[str]:
    text = " ".join(text.lower().split())
    return {text[i : i + SHINGLE] for i in range(max(1, len(text) - SHINGLE + 1))}


def _near_duplicates(rows: list[dict], train: list[dict]) -> set[str]:
    """Ids of rows whose context shares at least NEAR_DUP_JACCARD of its 5-gram shingles with a training row."""
    index: dict[str, list[int]] = {}
    train_sh = [_shingles(r["context"]) for r in train]
    for i, sh in enumerate(train_sh):
        for s in list(sh)[:: max(1, len(sh) // 12)]:  # a sparse sample of shingles is enough to find candidates
            index.setdefault(s, []).append(i)
    dup = set()
    for row in rows:
        sh = _shingles(row["context"])
        candidates = Counter(i for s in sh for i in index.get(s, ()))
        for i, _ in candidates.most_common(20):
            other = train_sh[i]
            if len(sh & other) / max(1, len(sh | other)) >= NEAR_DUP_JACCARD:
                dup.add(row["id"])
                break
    return dup


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    rows = [json.loads(line) for line in (args.data / "raw.jsonl").read_text().splitlines()]
    labels = {}
    labels_path = args.data / "natural_labels.jsonl"
    if labels_path.exists():
        labels = {d["id"]: d for d in map(json.loads, labels_path.read_text().splitlines())}

    kept, withheld, dropped = [], [], Counter()
    for row in rows:
        if row["source"] != "planted":
            verdict = labels.get(row["id"])
            if not verdict or not verdict["label"]:
                dropped[f"{row['source']}_unlabelled_or_no_majority"] += 1
                continue
            row.update(label=verdict["label"], reason=verdict["reason"], agreement=verdict["agreement"])
            if verdict["label"] == "real_secret":
                dropped[f"{row['source']}_real_secret_withheld"] += 1
                withheld.append(row)
                continue
        kept.append(row)

    by_split = {s: [r for r in kept if r["split"] == s] for s in ("train", "val", "test")}
    for split in ("val", "test"):
        dup = _near_duplicates(by_split[split], by_split["train"])
        dropped[f"{split}_near_duplicate_of_train"] += len(dup)
        by_split[split] = [r for r in by_split[split] if r["id"] not in dup]

    fields = ("id", "type", "value", "context", "label", "reason", "source", "kind", "rule_confidence", "package", "license")
    for split, split_rows in by_split.items():
        rng.shuffle(split_rows)
        (args.data / f"{split}.jsonl").write_text(
            "".join(
                json.dumps(
                    {k: r.get(k) for k in fields}
                    | {"messages": messages(r) + [{"role": "assistant", "content": answer(r["label"], r["reason"])}]}
                )
                + "\n"
                for r in split_rows
            )
        )
        print(f"{split}: {len(split_rows)} rows, labels {dict(Counter(r['label'] for r in split_rows))}, "
              f"sources {dict(Counter(r['source'] for r in split_rows))}")
    for split in ("train", "val", "test"):
        held = [r for r in withheld if r["split"] == split]
        (args.data / f"withheld_{split}.jsonl").write_text(
            "".join(json.dumps({k: r.get(k) for k in fields}) + "\n" for r in held)
        )
    print("dropped:", dict(dropped))


if __name__ == "__main__":
    main()

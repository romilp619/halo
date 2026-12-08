"""One table of every scored model: overall, and on the natural (real code) and planted rows apart.

    python bountyforge_triage/compare.py --data <test.jsonl> results/*.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import rule_baseline, score  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help="the split the results were scored on")
    parser.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    rows = {r["id"]: r for r in map(json.loads, args.data.read_text().splitlines())}

    table = [("BountyForge rules", {i: rule_baseline(r) for i, r in rows.items()})]
    for path in args.results:
        result = json.loads(path.read_text())
        preds = {p["id"]: p["pred"] for p in result.get("predictions", [])}
        if set(preds) != set(rows):
            print(f"skip {path.name}: scored {len(preds)} rows, not this split's {len(rows)}", file=sys.stderr)
            continue
        table.append((path.stem, preds))

    print(f"{'model':38} {'acc':>6} {'macroF1':>8} {'realRec':>8} {'noiseRm':>8} | {'natural acc':>11} {'planted acc':>11}")
    for name, preds in table:
        def sub(keep):
            ids = [i for i in rows if keep(rows[i])]
            return score([rows[i]["label"] for i in ids], [preds[i] for i in ids])
        s, nat, pla = sub(lambda r: True), sub(lambda r: r["source"] != "planted"), sub(lambda r: r["source"] == "planted")
        print(f"{name:38} {s['accuracy']:6.3f} {s['macro_f1']:8.3f} {s['real_secret_recall']:8.3f} {s['noise_removed']:8.3f} | "
              f"{nat['accuracy']:11.3f} {pla['accuracy']:11.3f}")


if __name__ == "__main__":
    main()

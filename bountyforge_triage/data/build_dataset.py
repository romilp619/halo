"""Build the raw triage examples from the npm corpus: natural findings plus planted ones.

Natural findings are what BountyForge flags in real package code; they get their labels from label_natural.py.
Planted findings carry their label from planted.py. Packages, not rows, are split into train/val/test, so a test
row never shares a file or a package with a training row.

    BOUNTYFORGE_PATH=<checkout> python build_dataset.py --corpus <npm dir> --out <data dir> --seed 7
"""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from findings import extract_findings
from planted import label_mix, make_plant, reason_for

WINDOW = 600  # characters of real code kept on each side of a plant; a finding's context needs 80
MAX_NATURAL_PER_FILE = 12
MAX_NATURAL_PER_TYPE_PER_PACKAGE = 4


def split_of(package: str, seed: int) -> str:
    bucket = int(hashlib.sha256(f"{seed}:{package}".encode()).hexdigest(), 16) % 100
    return "train" if bucket < 80 else "val" if bucket < 90 else "test"


def _row(**fields) -> dict:
    fields["id"] = hashlib.sha256(f"{fields['type']}|{fields['value']}|{fields['context']}".encode()).hexdigest()[:16]
    return fields


def _boundaries(content: str) -> list[int]:
    """Offsets just after a statement end, where inserted code still reads naturally."""
    marks = [i + 1 for i, ch in enumerate(content) if ch in ";\n}" and i + 1 < len(content)]
    return marks or [len(content)]


def natural_rows(pkg: dict, path: Path, content: str, rng: random.Random, per_type: Counter) -> list[dict]:
    found = extract_findings(content)
    rng.shuffle(found)
    rows = []
    for f in found:
        if len(rows) >= MAX_NATURAL_PER_FILE:
            break
        if per_type[f.type] >= MAX_NATURAL_PER_TYPE_PER_PACKAGE:
            continue
        per_type[f.type] += 1
        rows.append(
            _row(
                source="natural", package=pkg["package"], file=str(path), kind=None, label=None,
                type=f.type, value=f.value, context=f.context, rule_confidence=f.rule_confidence,
            )
        )
    return rows


def planted_rows(pkg: dict, path: Path, content: str, rng: random.Random, n: int) -> list[dict]:
    rows = []
    marks = _boundaries(content)
    for _ in range(n):
        kind, label = label_mix(rng)
        plant = make_plant(rng, kind, label)
        at = rng.choice(marks)
        before, after = content[max(0, at - WINDOW) : at], content[at : at + WINDOW]
        sep = "\n" if rng.random() < 0.7 else ""
        window = before + sep + plant.snippet + sep + after
        start = len(before) + len(sep) + plant.snippet.index(plant.value)
        end = start + len(plant.value)
        for f in extract_findings(window):
            if f.start < end and f.end > start:
                rows.append(
                    _row(
                        source="planted", package=pkg["package"], file=str(path), kind=kind, label=plant.label,
                        reason=reason_for(kind, plant.label, plant.doc), doc_shape=plant.doc, type=f.type, value=f.value, context=f.context,
                        rule_confidence=f.rule_confidence,
                    )
                )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", type=Path, required=True, help="output folder of collect_js.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--plants-per-file", type=int, default=4)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    packages = [json.loads(line) for line in (args.corpus / "manifest.jsonl").read_text().splitlines() if line.strip()]
    rows, seen = [], set()
    for pkg in packages:
        split = split_of(pkg["package"], args.seed)
        per_type: Counter = Counter()
        for rel in pkg["files"]:
            path = args.corpus / pkg["dir"] / rel
            content = path.read_text(encoding="utf-8", errors="ignore")
            for row in natural_rows(pkg, Path(pkg["dir"]) / rel, content, rng, per_type) + planted_rows(
                pkg, Path(pkg["dir"]) / rel, content, rng, args.plants_per_file
            ):
                if row["id"] in seen:
                    continue
                seen.add(row["id"])
                row["split"] = split
                row["license"] = pkg["license"]
                row["package_version"] = pkg["version"]
                rows.append(row)

    out = args.out / "raw.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} rows -> {out}")
    print("by source/split:", Counter((r["source"], r["split"]) for r in rows))
    print("planted labels:", Counter(r["label"] for r in rows if r["source"] == "planted"))
    print("natural types:", Counter(r["type"] for r in rows if r["source"] == "natural").most_common(15))


if __name__ == "__main__":
    main()

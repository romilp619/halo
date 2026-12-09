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
from planted import VALUES, label_mix, make_plant, reason_for

WINDOW = 600  # characters of real code kept on each side of a plant; a finding's context needs 80
MAX_NATURAL_PER_FILE = 12
MAX_NATURAL_PER_TYPE_PER_PACKAGE = 4
PLANT_ATTEMPTS = 6


def split_of(package: str, seed: int, test_share: int = 10) -> str:
    """train/val/test by a hash of the package, so one package never spans two splits."""
    bucket = int(hashlib.sha256(f"{seed}:{package}".encode()).hexdigest(), 16) % 100
    return "test" if bucket >= 100 - test_share else "val" if bucket >= 90 - test_share else "train"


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
    """n plants of balanced labels; a plant BountyForge does not report is retried with another kind of the same
    label, so kinds its regexes rarely catch do not thin out their label."""
    rows = []
    marks = _boundaries(content)
    for _ in range(n):
        kind, label = label_mix(rng)
        for _attempt in range(PLANT_ATTEMPTS):
            found = _plant_once(pkg, path, content, rng, marks, kind, label)
            if found:
                rows += found
                break
            kind = rng.choice([k for k, makers in VALUES.items() if label in makers])
    return rows


def _plant_once(pkg: dict, path: Path, content: str, rng: random.Random, marks: list[int], kind: str, label: str) -> list[dict]:
    plant = make_plant(rng, kind, label)
    at = rng.choice(marks)
    before, after = content[max(0, at - WINDOW) : at], content[at : at + WINDOW]
    sep = "\n" if rng.random() < 0.7 else ""
    window = before + sep + plant.snippet + sep + after
    start = len(before) + len(sep) + plant.snippet.index(plant.value)
    end = start + len(plant.value)
    return [
        _row(
            source="planted", package=pkg["package"], file=str(path), kind=kind, label=plant.label,
            reason=reason_for(kind, plant.label, plant.doc), doc_shape=plant.doc, type=f.type, value=f.value, context=f.context,
            rule_confidence=f.rule_confidence,
        )
        for f in extract_findings(window)
        if f.start < end and f.end > start
    ]

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", type=Path, required=True, help="output folder of collect_js.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--plants-per-file", type=int, default=4)
    parser.add_argument("--live", type=Path, help="output folder of collect_live.py: natural findings only")
    parser.add_argument("--live-test-share", type=int, default=30, help="percent of live hosts held out for test")
    args = parser.parse_args()
    rng = random.Random(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    packages = [json.loads(line) for line in (args.corpus / "manifest.jsonl").read_text().splitlines() if line.strip()]
    corpora = [(args.corpus, packages, False)]
    if args.live:
        live = [json.loads(line) for line in (args.live / "manifest.jsonl").read_text().splitlines() if line.strip()]
        corpora.append((args.live, live, True))
    rows, seen = [], set()
    for corpus, pkgs, is_live in corpora:
        for pkg in pkgs:
            split = split_of(pkg["package"], args.seed, args.live_test_share if is_live else 10)
            per_type: Counter = Counter()
            for rel in pkg["files"]:
                path = corpus / pkg["dir"] / rel
                content = path.read_text(encoding="utf-8", errors="ignore")
                found = natural_rows(pkg, Path(pkg["dir"]) / rel, content, rng, per_type)
                if is_live:
                    for row in found:
                        row["source"] = "live"
                else:
                    found += planted_rows(pkg, Path(pkg["dir"]) / rel, content, rng, args.plants_per_file)
                for row in found:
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
    print("natural/live types:", Counter(r["type"] for r in rows if r["source"] != "planted").most_common(15))


if __name__ == "__main__":
    main()

"""Scores for the triage task, shared by every evaluator (the fine-tuned model, API models, BountyForge's rules)."""

from collections import Counter

from prompt import LABELS


def score(gold: list[str], pred: list[str | None]) -> dict:
    """Accuracy, macro-F1, per-label precision/recall/F1, and the two numbers a hunter feels.

    real_secret_recall: share of real secrets the triage keeps (missing one is the costly error).
    noise_removed: share of non-real findings it clears away, i.e. alerts a hunter no longer has to check.
    """
    n = len(gold)
    per_label = {}
    for label in LABELS:
        tp = sum(g == label and p == label for g, p in zip(gold, pred))
        fp = sum(g != label and p == label for g, p in zip(gold, pred))
        fn = sum(g == label and p != label for g, p in zip(gold, pred))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[label] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}
    present = [label for label in LABELS if per_label[label]["support"]]
    noise = [(g, p) for g, p in zip(gold, pred) if g != "real_secret"]
    return {
        "n": n,
        "accuracy": sum(g == p for g, p in zip(gold, pred)) / n if n else 0.0,
        "macro_f1": sum(per_label[label]["f1"] for label in present) / len(present) if present else 0.0,
        "real_secret_recall": per_label["real_secret"]["recall"],
        "noise_removed": sum(p is not None and p != "real_secret" for _, p in noise) / len(noise) if noise else 0.0,
        "unparsed": sum(p is None for p in pred),
        "per_label": per_label,
        "confusion": {g: dict(Counter(p for gg, p in zip(gold, pred) if gg == g)) for g in LABELS},
    }


def rule_baseline(finding: dict) -> str:
    """BountyForge's shipped behaviour: a LOW-confidence hit is treated as noise, everything else as a real secret."""
    return "false_positive" if finding.get("rule_confidence") == "LOW" else "real_secret"

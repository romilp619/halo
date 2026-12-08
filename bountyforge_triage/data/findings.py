"""BountyForge secret findings, extracted exactly as BountyForge's JSAnalyzer reports them.

The regexes and the rule-based confidence come from BountyForge itself (github.com/romilp619/BountyForge-Toolkit),
so a finding here has the same type, value and context window the tool shows a hunter. Set BOUNTYFORGE_PATH to a
checkout, or install the toolkit, before importing this module.
"""

import os
import sys
from dataclasses import asdict, dataclass

if os.environ.get("BOUNTYFORGE_PATH"):
    sys.path.insert(0, os.environ["BOUNTYFORGE_PATH"])

from bountyforge.analyzer import _secret_confidence  # noqa: E402
from bountyforge.patterns import SECRET_PATTERNS  # noqa: E402

# Patterns that report where something is (an IP, a bucket URL, an env var name), not a credential. The triage
# model judges credentials, so these stay out of the dataset.
INFORMATIONAL = frozenset(
    {
        "Internal IP (RFC1918)",
        "Localhost Reference",
        "Debug Mode Enabled",
        "Source Map Reference",
        "Webpack Chunk Map",
        "Environment Variable",
        "S3 Bucket URL",
        "GCS Bucket URL",
        "Azure Blob URL",
        "Firebase URL",
    }
)
CREDENTIAL_PATTERNS = {name: rx for name, rx in SECRET_PATTERNS.items() if name not in INFORMATIONAL}

LABELS = ("real_secret", "public_by_design", "test_or_placeholder", "false_positive")


@dataclass
class Finding:
    type: str
    value: str
    context: str
    line: int
    start: int
    end: int
    rule_confidence: str  # BountyForge's own guess: HIGH, MEDIUM or LOW

    def to_dict(self) -> dict:
        return asdict(self)


def extract_findings(content: str) -> list[Finding]:
    """Every credential finding in one JS file, deduplicated per (type, value) as BountyForge does."""
    findings, seen = [], set()
    for name, pattern in CREDENTIAL_PATTERNS.items():
        for match in pattern.finditer(content):
            value = match.group(0)[:250]
            if (name, value) in seen:
                continue
            seen.add((name, value))
            start = max(0, match.start() - 80)
            end = min(len(content), match.end() + 80)
            context = content[start:end].replace("\n", " ").strip()[:200]
            confidence, _ = _secret_confidence(name, value, context)
            findings.append(
                Finding(
                    type=name,
                    value=value,
                    context=context,
                    line=content[: match.start()].count("\n") + 1,
                    start=match.start(),
                    end=match.end(),
                    rule_confidence=confidence,
                )
            )
    return findings


def rule_baseline_label(finding: dict) -> str:
    """What BountyForge's hand-written rules conclude today: LOW confidence means not actionable."""
    return "false_positive" if finding["rule_confidence"] == "LOW" else "real_secret"

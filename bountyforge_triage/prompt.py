"""The triage task as the model sees it: one prompt format for labelling, training and evaluation."""

import json
import re

LABELS = ("real_secret", "public_by_design", "test_or_placeholder", "false_positive")

SYSTEM = """You triage findings from BountyForge, a secret scanner for JavaScript used in bug bounty hunting.
Each finding is a regex hit: the pattern that fired, the matched value, and up to 200 characters of surrounding code.
Decide what the hit really is. Answer with exactly one label:

real_secret          A working credential that must not be in client code: grants access to an account, API, database or service
                     (live secret keys, tokens, webhook URLs with their secret part, private keys, passwords, server-side API keys).
public_by_design     A real key that the vendor designs to be public in browser code (Stripe pk_live, Sentry DSN, Firebase web
                     apiKey, Google Maps browser key, Algolia search-only key, Supabase anon key). Not a vulnerability by itself.
test_or_placeholder  The value is a test-mode key, a documented example, a default or dummy value, or a placeholder
                     (sk_test_, AKIAIOSFODNN7EXAMPLE, YOUR_API_KEY, xxxx, changeme, localhost credentials).
false_positive       Not a credential at all: UI text, a hash, an identifier, a variable name, minified code, or a pattern that
                     matched by accident.

Reply in exactly two lines:
label: <one of the four labels>
reason: <one short sentence citing the evidence>"""


def user_message(finding: dict) -> str:
    return (
        f"pattern: {finding['type']}\n"
        f"value: {finding['value']}\n"
        f"context: {finding['context']}"
    )


def messages(finding: dict) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(finding)}]


def answer(label: str, reason: str) -> str:
    return f"label: {label}\nreason: {reason}"


def parse_label(text: str) -> str | None:
    """The label in a reply, or None when the reply names none of the four."""
    match = re.search(r"label\s*:\s*([a-z_]+)", text or "", re.IGNORECASE)
    if match and match.group(1).lower() in LABELS:
        return match.group(1).lower()
    for label in LABELS:  # a reply that drops the 'label:' prefix but still names exactly one label
        if label in (text or "").lower():
            return label
    return None


def parse_reason(text: str) -> str:
    match = re.search(r"reason\s*:\s*(.+)", text or "", re.IGNORECASE)
    return match.group(1).strip() if match else ""


def to_json(finding: dict) -> str:
    return json.dumps({k: finding[k] for k in ("type", "value", "context")})

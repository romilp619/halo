"""Collect the JavaScript of your own private Intigriti programs, for a personal real-world check that stays local.

Private program scope is confidential, so nothing here goes to a third party: pages and scripts are fetched straight
from this machine (no Firecrawl), the output folder is readable only by you, and its findings are never published,
trained on or sent to a hosted labelling model. Each program's rules are honoured: a program whose rules forbid
automated tools or scanners is skipped, a required User-Agent or request header is sent, and requests are spaced
at least a second apart.

    python collect_private.py --out <dir outside the repo>
"""

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from collect_live import INTIGRITI, MAX_SCRIPTS, UA, _host_of, _intigriti_json, script_urls

FORBIDS_AUTOMATION = re.compile(
    r"(do\s*\*?\s*not\*?\s*(automatically|use\s+(any\s+)?(automat|scanner))|no\s+automat|automat\w*\s+(scan\w*|tool\w*|test\w*)"
    r"[^.\n]{0,40}(not\s+(allowed|permitted)|prohibited|forbidden)|strictly\s+prohibited)",
    re.IGNORECASE,
)
MAX_FILE = 2_000_000


def _programs(key: str) -> list[dict]:
    out = []
    for p in _intigriti_json(f"{INTIGRITI}?limit=500", key)["records"]:
        if p["confidentialityLevel"]["value"] == "Public" or p["status"]["value"] != "Open":
            continue
        try:
            detail = _intigriti_json(f"{INTIGRITI}/{p['id']}", key)
        except urllib.error.HTTPError:
            continue
        out.append(detail)
    return out


def _headers(rules: dict) -> dict:
    req = rules.get("testingRequirements") or {}
    headers = {"User-Agent": req.get("userAgent") or UA, "Accept": "*/*"}
    extra = req.get("requestHeader")
    if extra and ":" in extra:
        name, value = extra.split(":", 1)
        headers[name.strip()] = value.strip()
    return headers


def _get(url: str, headers: dict) -> bytes | None:
    time.sleep(1.0)
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=25) as r:
            data = r.read(MAX_FILE + 1)
            return None if len(data) > MAX_FILE else data
    except (urllib.error.URLError, TimeoutError, ValueError, ConnectionError, OSError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hosts-per-program", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    os.chmod(args.out, 0o700)
    manifest = args.out / "manifest.jsonl"
    done = {json.loads(l)["package"] for l in manifest.read_text().splitlines()} if manifest.exists() else set()

    skipped = used = 0
    with manifest.open("a") as mf:
        for program in _programs(os.environ["INTIGRITI_API_KEY"]):
            rules = program["rulesOfEngagement"]["content"]
            if FORBIDS_AUTOMATION.search(rules.get("description") or ""):
                skipped += 1
                continue
            used += 1
            headers = _headers(rules)
            hosts = []
            for asset in (program.get("domains") or {}).get("content", []):
                if "out of scope" in asset["tier"]["value"].lower() or asset["type"]["value"].lower() not in {"url", "wildcard"}:
                    continue
                host = _host_of(asset["endpoint"])
                if host and host not in hosts:
                    hosts.append(host)
            for host in hosts[: args.hosts_per_program]:
                if host in done:
                    continue
                page = f"https://{host}/"
                html = _get(page, headers)
                if not html:
                    continue
                html = html.decode("utf-8", errors="ignore")
                files, urls = [], []
                for i, src in enumerate(script_urls(page, html)[:MAX_SCRIPTS]):
                    data = _get(src, headers)
                    if data:
                        (args.out / host).mkdir(parents=True, exist_ok=True)
                        (args.out / host / f"{i}.js").write_bytes(data)
                        files.append(f"{i}.js")
                        urls.append(src)
                if files:
                    done.add(host)
                    mf.write(json.dumps({"package": host, "dir": host, "version": "", "license": "private",
                                         "program": program["handle"], "files": files, "urls": urls}) + "\n")
                    mf.flush()
                    print(f"{len(done)} hosts ({len(files)} scripts from the latest)", flush=True)
    print(f"done: {len(done)} hosts; {used} programs used, {skipped} skipped because their rules forbid automation")


if __name__ == "__main__":
    main()

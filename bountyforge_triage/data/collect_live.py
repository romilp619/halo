"""Collect the JavaScript that live bug bounty targets serve, for a real-world slice of the dataset.

Hosts come from the in-scope web assets of public HackerOne and Bugcrowd programs (arkadiyt/bounty-targets-data)
and, when INTIGRITI_API_KEY is set, of open public Intigriti programs. Private and invite-only programs are never
used: their scope is confidential.
Firecrawl renders each host's page in a browser, so scripts the page injects at runtime are found too; the bundles
themselves are then fetched with plain GET requests, as any visitor's browser would. Nothing is sent but GETs of
public pages and files.

Writes <out>/<host>/<n>.js and <out>/manifest.jsonl in collect_js.py's format (package = host), and resumes from it.

    python collect_live.py --out <dir> [--max-hosts 400]
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

TARGET_LISTS = {
    "hackerone": "https://raw.githubusercontent.com/arkadiyt/bounty-targets-data/main/data/hackerone_data.json",
    "bugcrowd": "https://raw.githubusercontent.com/arkadiyt/bounty-targets-data/main/data/bugcrowd_data.json",
}
INTIGRITI = "https://api.intigriti.com/external/researcher/v1/programs"
FIRECRAWL = "https://api.firecrawl.dev/v2/scrape"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
MAX_SCRIPTS = 15
MAX_FILE = 2_000_000
HOST_RE = re.compile(r"^(?:[a-z0-9-]+\.)+[a-z]{2,}$")


def _host_of(asset: str) -> str | None:
    asset = asset.strip().lower()
    if asset.startswith("*."):
        asset = "www." + asset[2:]
    if "://" not in asset:
        asset = "https://" + asset
    try:
        host = (urllib.parse.urlsplit(asset).hostname or "").strip(".")
    except ValueError:  # scope text that is not a URL, such as "[all subdomains]"
        return None
    return host if HOST_RE.match(host) and "*" not in host else None


def _program_list(url: str, cache: Path) -> list[dict]:
    """The program list, downloaded once into the output folder so a resumed crawl ranks hosts the same way."""
    if not cache.exists():
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=600) as r:
                    cache.write_bytes(r.read())
                break
            except (urllib.error.URLError, TimeoutError):
                if attempt == 3:
                    raise
                time.sleep(15)
    return json.loads(cache.read_text())


def target_hosts(rng: random.Random, out_dir: Path) -> list[tuple[str, str, str]]:
    """(host, platform, program) for up to two in-scope web hosts per program, shuffled."""
    out = []
    for platform, url in TARGET_LISTS.items():
        programs = _program_list(url, out_dir / f"programs-{platform}.json")
        for prog in programs:
            hosts = []
            for t in prog.get("targets", {}).get("in_scope", []):
                kind = (t.get("asset_type") or t.get("type") or "").lower()
                asset = t.get("asset_identifier") or t.get("target") or ""
                if kind in {"url", "wildcard", "website"}:
                    host = _host_of(asset)
                    if host and host not in hosts:
                        hosts.append(host)
            name = prog.get("handle") or prog.get("name") or prog.get("url", "")
            out += [(h, platform, name) for h in hosts[:2]]
    if os.environ.get("INTIGRITI_API_KEY"):
        out += _intigriti_hosts(os.environ["INTIGRITI_API_KEY"])
    rng.shuffle(out)
    return out


def _intigriti_json(url: str, key: str):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def _intigriti_hosts(key: str) -> list[tuple[str, str, str]]:
    """Up to two in-scope web hosts of each open, public Intigriti program."""
    programs = [
        p for p in _intigriti_json(f"{INTIGRITI}?limit=500", key)["records"]
        if p["confidentialityLevel"]["value"] == "Public" and p["status"]["value"] == "Open"
    ]

    def hosts_of(program):
        try:
            detail = _intigriti_json(f"{INTIGRITI}/{program['id']}", key)
        except urllib.error.HTTPError:  # a program whose detail this account may not read
            return []
        hosts = []
        for asset in (detail.get("domains") or {}).get("content", []):
            in_scope = "out of scope" not in asset["tier"]["value"].lower()
            if in_scope and asset["type"]["value"].lower() in {"url", "wildcard"}:
                host = _host_of(asset["endpoint"])
                if host and host not in hosts:
                    hosts.append(host)
        return [(h, "intigriti", program["handle"]) for h in hosts[:2]]

    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        return [h for hosts in pool.map(hosts_of, programs) for h in hosts]


def _get(url: str, limit: int = MAX_FILE) -> bytes | None:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            data = r.read(limit + 1)
            return None if len(data) > limit else data
    except (urllib.error.URLError, TimeoutError, ValueError, ConnectionError, OSError):
        return None


def rendered_html(url: str, key: str) -> str | None:
    body = json.dumps({"url": url, "formats": ["rawHtml"], "timeout": 45000}).encode()
    for attempt in range(4):
        req = urllib.request.Request(FIRECRAWL, data=body, headers={"Authorization": f"Bearer {key}",
                                                                     "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.load(r).get("data", {}).get("rawHtml")
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 502, 503):
                time.sleep(10 * (attempt + 1))
                continue
            return None
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            return None
    return None


def script_urls(page_url: str, html: str) -> list[str]:
    urls = []
    for src in re.findall(r"<script[^>]+src=[\"']([^\"']+)[\"']", html, re.IGNORECASE):
        full = urllib.parse.urljoin(page_url, src.strip())
        if full.startswith("http") and full not in urls:
            urls.append(full)
    return urls[:MAX_SCRIPTS]


def collect_host(entry, out: Path, key: str) -> dict | None:
    host, platform, program = entry
    page = f"https://{host}/"
    html = rendered_html(page, key)
    if not html:
        return None
    files, inline = [], re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.IGNORECASE | re.DOTALL)
    host_dir = out / host
    for i, src in enumerate(script_urls(page, html)):
        data = _get(src)
        if not data:
            continue
        host_dir.mkdir(parents=True, exist_ok=True)
        (host_dir / f"{i}.js").write_bytes(data)
        files.append({"path": f"{i}.js", "url": src})
    blob = "\n;\n".join(s for s in inline if len(s.strip()) > 40)
    if blob:
        host_dir.mkdir(parents=True, exist_ok=True)
        (host_dir / "inline.js").write_text(blob)
        files.append({"path": "inline.js", "url": page + "#inline"})
    if not files:
        return None
    return {"package": host, "dir": host, "version": hashlib.sha256(html.encode()).hexdigest()[:12],
            "license": "public-web", "platform": platform, "program": program,
            "files": [f["path"] for f in files], "urls": [f["url"] for f in files]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-hosts", type=int, default=400)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    key = os.environ["FIRECRAWL_API_KEY"]
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "manifest.jsonl"
    tried_file = args.out / "tried.txt"
    done = {json.loads(l)["package"] for l in manifest.read_text().splitlines()} if manifest.exists() else set()
    tried = set(tried_file.read_text().split()) if tried_file.exists() else set()

    hosts = [e for e in target_hosts(random.Random(args.seed), args.out) if e[0] not in tried]
    print(f"{len(hosts)} candidate hosts, {len(done)} collected", flush=True)
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool, manifest.open("a") as mf, tried_file.open("a") as tf:
        pending = iter(hosts)
        futures = {pool.submit(collect_host, e, args.out, key): e for e in [next(pending) for _ in range(args.workers)]}
        while futures and len(done) < args.max_hosts:
            finished, _ = concurrent.futures.wait(futures, return_when=concurrent.futures.FIRST_COMPLETED)
            for fut in finished:
                entry = futures.pop(fut)
                tf.write(entry[0] + "\n")
                tf.flush()
                record = fut.result()
                if record and len(done) < args.max_hosts:
                    done.add(record["package"])
                    mf.write(json.dumps(record) + "\n")
                    mf.flush()
                    print(f"{len(done)}/{args.max_hosts} {entry[0]}: {len(record['files'])} scripts", flush=True)
                nxt = next(pending, None)
                if nxt:
                    futures[pool.submit(collect_host, nxt, args.out, key)] = nxt
    print(f"done: {len(done)} hosts in {args.out}")


if __name__ == "__main__":
    main()

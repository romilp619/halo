"""Download JavaScript from permissively licensed npm packages: the code the triage dataset is built on.

Each package's tarball is fetched from the public npm registry, and only its JS files are kept, under
<out>/<package>/<path>. Nothing is executed. A manifest records package, version, licence and file list,
so the dataset can credit every source and split train/test by package.

    python collect_js.py --out ~/hackathon_projects/bountyforge-data/npm --max-packages 400
"""

import argparse
import io
import json
import re
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REGISTRY = "https://registry.npmjs.org"
PERMISSIVE = {"MIT", "ISC", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0", "0BSD", "Unlicense", "MIT-0"}
JS_SUFFIXES = (".js", ".mjs", ".cjs")
# Search terms chosen to reach code that handles keys and tokens (SDKs, auth, payments) as well as plain UI code.
QUERIES = (
    # login forms, auth UIs and translations: where the password/token/secret regexes fire on UI text
    "login form", "auth ui", "sign in component", "password strength", "form validation", "i18n", "locale messages",
    "translations", "otp input", "two factor", "session", "credentials", "api key", "token refresh", "keychain",
    "sdk", "api client", "browser sdk", "analytics", "payments", "stripe", "firebase", "auth", "oauth", "jwt",
    "aws", "google maps", "mapbox", "sentry", "twilio", "slack", "discord", "telegram", "github api", "sendgrid",
    "mailgun", "algolia", "supabase", "shopify", "react", "vue", "ui components", "charts", "http client", "graphql",
    "websocket", "storage", "upload", "crypto", "config", "env", "logger", "cli", "webpack plugin", "testing",
)
MAX_FILE_BYTES = 1_500_000
MAX_FILES_PER_PACKAGE = 12
MAX_BYTES_PER_PACKAGE = 4_000_000
USER_AGENT = "bountyforge-triage-dataset/0.1"


def _get(url: str, timeout: int = 60, attempts: int = 6) -> bytes:
    """GET with backoff on 429 and 5xx: the registry's search endpoint rate-limits bursts."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code != 429 and exc.code < 500 or attempt == attempts - 1:
                raise
            time.sleep(min(60, 5 * 2**attempt))
    raise AssertionError("unreachable")


def search_packages(query: str, size: int = 100) -> list[str]:
    params = urllib.parse.urlencode({"text": query, "size": size, "popularity": 1.0, "quality": 0.5})
    data = json.loads(_get(f"{REGISTRY}/-/v1/search?{params}"))
    return [obj["package"]["name"] for obj in data.get("objects", [])]


def _licence(meta: dict) -> str:
    value = meta.get("license")
    if isinstance(value, dict):
        value = value.get("type")
    return str(value or "").strip()


def _wanted(path: str) -> bool:
    lowered = path.lower()
    if not lowered.endswith(JS_SUFFIXES) or lowered.endswith((".d.ts", ".test.js", ".spec.js")):
        return False
    return not re.search(r"(^|/)(node_modules|__tests__|test|tests)/", lowered)


def fetch_package(name: str, out_root: Path) -> dict | None:
    """Download one package's JS files. Returns its manifest entry, or None when it is skipped."""
    meta = json.loads(_get(f"{REGISTRY}/{urllib.parse.quote(name, safe='@')}/latest"))
    licence = _licence(meta)
    if licence not in PERMISSIVE:
        return None
    tarball = _get(meta["dist"]["tarball"], timeout=120)
    safe_name = name.replace("/", "__")
    files, total = [], 0
    with tarfile.open(fileobj=io.BytesIO(tarball), mode="r:gz") as archive:
        members = [m for m in archive.getmembers() if m.isfile() and _wanted(m.name)]
        # Bundles in dist/ and build/ look most like what BountyForge sees on live sites, so take them first.
        members.sort(key=lambda m: (not re.search(r"/(dist|build|umd|bundles?)/", m.name), -m.size))
        for member in members:
            if len(files) >= MAX_FILES_PER_PACKAGE or total + member.size > MAX_BYTES_PER_PACKAGE:
                break
            if member.size == 0 or member.size > MAX_FILE_BYTES:
                continue
            rel = member.name.split("/", 1)[-1]
            if ".." in Path(rel).parts:
                continue
            content = archive.extractfile(member).read()
            target = out_root / safe_name / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            files.append(rel)
            total += member.size
    if not files:
        return None
    return {"package": name, "dir": safe_name, "version": meta["version"], "license": licence, "files": files}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-packages", type=int, default=400)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.jsonl"
    done = set()
    if manifest_path.exists():
        done = {json.loads(line)["package"] for line in manifest_path.read_text().splitlines() if line.strip()}

    names: list[str] = []
    for query in QUERIES:
        for name in search_packages(query):
            if name not in names:
                names.append(name)
        time.sleep(2)
    print(f"{len(names)} candidate packages, {len(done)} already collected")

    kept = len(done)
    with manifest_path.open("a") as manifest:
        for name in names:
            if kept >= args.max_packages:
                break
            if name in done:
                continue
            try:
                entry = fetch_package(name, args.out)
            except Exception as exc:  # one bad package must not stop the crawl
                print(f"skip {name}: {type(exc).__name__}: {exc}")
                continue
            if entry is None:
                continue
            manifest.write(json.dumps(entry) + "\n")
            manifest.flush()
            kept += 1
            if kept % 25 == 0:
                print(f"{kept} packages collected")
            time.sleep(0.1)
    print(f"done: {kept} packages in {args.out}")


if __name__ == "__main__":
    main()

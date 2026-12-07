#!/usr/bin/env python3
"""Pinned, resumable public-dataset download with size/SHA-256 verification.

No credentials or personal-information forms are submitted. Manifest format:
{"files": [{"url": "https://...", "path": "raw/...", "sha256": "...", "bytes": 123}]}
Run from this repository root. Sources and hashes are pinned in data/download_manifest.json.
"""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
import time
from urllib.parse import urlparse


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download(item, resolve=(), proxy=None):
    url, path = item["url"], Path(item["path"])
    if urlparse(url).scheme != "https" or not item.get("sha256") or len(item["sha256"]) != 64:
        raise ValueError("HTTPS source and an independently supplied SHA-256 are required")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    started = time.time()
    if path.exists():
        actual = digest(path)
        if actual != item["sha256"]:
            raise ValueError(f"Existing file hash mismatch: {path}")
        return {**item, "state": "verified_existing", "actual_sha256": actual}
    print(f"Downloading {path} ({item.get('bytes', 'unknown')} bytes)", flush=True)
    log = partial.with_suffix(partial.suffix + ".log")
    with log.open("a") as output:
        transport = [part for entry in resolve for part in ("--resolve", entry)]
        if proxy:
            transport += ["--proxy", proxy]
        if item.get("user_agent"):
            transport += ["--user-agent", item["user_agent"]]
        process = subprocess.run(["curl", "--ipv4", "--http1.1", *transport, "--fail", "--location", "--silent", "--show-error", "--retry", "4",
            "--retry-all-errors", "--connect-timeout", "15", "--speed-limit", "1024", "--speed-time", "45",
            "--continue-at", "-", "--output", str(partial), url], stdout=output, stderr=output)
    if process.returncode:
        return {**item, "state": "download_failed", "curl_exit": process.returncode,
                "partial_bytes": partial.stat().st_size if partial.exists() else 0, "log": str(log)}
    actual = digest(partial)
    if actual != item["sha256"] or (item.get("bytes") and partial.stat().st_size != item["bytes"]):
        return {**item, "state": "integrity_failed", "actual_sha256": actual, "actual_bytes": partial.stat().st_size}
    partial.rename(path)
    record = {**item, "state": "downloaded_verified", "actual_sha256": actual,
              "actual_bytes": path.stat().st_size, "elapsed_seconds": time.time() - started}
    path.with_suffix(path.suffix + ".provenance.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"Verified {path}", flush=True)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--report", required=True)
    parser.add_argument("--resolve", action="append", default=[], help="Optional curl DNS transport override host:port:IP; TLS verification remains enabled")
    parser.add_argument("--proxy", help="Optional existing system proxy URL; no system settings are changed")
    args = parser.parse_args()
    manifest = json.loads(Path(args.manifest).read_text())
    results = []
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(download, item, args.resolve, args.proxy) for item in manifest["files"]]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            report.write_text(json.dumps({"sources": manifest.get("sources"), "files": results}, indent=2) + "\n")
    if any(r["state"] not in {"verified_existing", "downloaded_verified"} for r in results):
        raise SystemExit("Some downloads failed; inspect the report and rerun to resume partial files")


if __name__ == "__main__":
    main()

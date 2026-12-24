"""Small stdlib HTTP downloader with pinned-hash verification and resume."""
from __future__ import annotations

import hashlib
import ssl
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

try:
    import certifi
except ImportError:  # A fresh venv can use the CA bundle bundled with pip.
    from pip._vendor import certifi

USER_AGENT = "local-multimodal-agent/1.0 (course project; local indexing)"
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            data = fh.read(chunk_size)
            if not data:
                break
            digest.update(data)
    return digest.hexdigest()


def format_mib(size: int) -> str:
    return f"{size / (1024 * 1024):.1f} MiB"


def download_file(
    url: str,
    destination: Path,
    *,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
    attempts: int = 4,
) -> str:
    """Download url to destination, resuming a partial .part file when possible.

    Returns "cached" if an existing destination already passes checks, otherwise
    "downloaded". Network errors are retried; a checksum mismatch is fatal.
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.is_file():
        size_ok = expected_size is None or destination.stat().st_size == expected_size
        if size_ok and (expected_sha256 is None or sha256_file(destination) == expected_sha256):
            return "cached"

    part = destination.with_name(destination.name + ".part")
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        offset = part.stat().st_size if part.exists() else 0
        if expected_size is not None and offset == expected_size:
            break
        headers = {"User-Agent": USER_AGENT}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=120, context=SSL_CONTEXT) as response:
                status = getattr(response, "status", 200)
                if offset and status != 206:
                    # The server ignored Range; start over instead of corrupting the file.
                    offset = 0
                mode = "ab" if offset else "wb"
                with part.open(mode) as out:
                    while True:
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        out.write(block)
            got = part.stat().st_size if part.exists() else 0
            if expected_size is not None and got != expected_size:
                raise OSError(f"incomplete download: got {got} bytes, expected {expected_size}")
            break
        except urllib.error.HTTPError as exc:
            # A stale partial file can cause 416. Drop it and retry.
            if offset and exc.code == 416:
                print(f"    resume rejected (HTTP 416); restarting file", file=sys.stderr, flush=True)
                try:
                    part.unlink()
                except FileNotFoundError:
                    pass
            last_error = exc
            if attempt == attempts:
                raise
            wait = min(2 * attempt, 8)
            print(f"    attempt {attempt}/{attempts} failed: {exc!r}; retrying in {wait}s", file=sys.stderr, flush=True)
            time.sleep(wait)
        except Exception as exc:
            last_error = exc
            if attempt == attempts:
                raise
            wait = min(2 * attempt, 8)
            print(f"    attempt {attempt}/{attempts} failed: {exc!r}; retrying in {wait}s", file=sys.stderr, flush=True)
            time.sleep(wait)

    if not part.exists():
        raise RuntimeError(f"download did not produce a file: {url}") from last_error
    if expected_size is not None and part.stat().st_size != expected_size:
        raise OSError(f"size mismatch for {destination.name}: {part.stat().st_size} != {expected_size}")
    if expected_sha256 is not None:
        actual = sha256_file(part)
        if actual != expected_sha256:
            part.unlink(missing_ok=True)
            raise ValueError(f"SHA256 mismatch for {destination.name}: {actual} != {expected_sha256}")
    part.replace(destination)
    return "downloaded"

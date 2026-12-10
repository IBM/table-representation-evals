"""Download public, pinned model files into the declared artifact directory."""

import hashlib
from pathlib import Path
import urllib.request


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download_verified(url: str, destination: Path, expected: str, *, offline: bool = False) -> Path:
    if destination.exists():
        if sha256(destination) != expected:
            raise RuntimeError(f"Artifact checksum mismatch: {destination}. Move the changed file aside before reacquiring.")
        return destination
    if offline:
        raise FileNotFoundError(f"Offline artifact missing: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"User-Agent": "TEmBed-Studio-artifact-setup/0.2"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=180) as response:
        resumable = offset and response.status == 206 and response.headers.get("Content-Range", "").startswith(f"bytes {offset}-")
        mode = "ab" if resumable else "wb"
        with partial.open(mode) as output:
            while chunk := response.read(4 * 1024 * 1024):
                output.write(chunk)
    if sha256(partial) != expected:
        raise RuntimeError(f"Downloaded checksum mismatch: {partial}")
    partial.replace(destination)
    return destination

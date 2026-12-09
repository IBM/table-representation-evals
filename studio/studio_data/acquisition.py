"""Download only pinned public artifacts and verify every byte identity."""

from __future__ import annotations

import hashlib
import json
import struct
import urllib.request
import zlib
from pathlib import Path

from .store import DATA_ROOT, ROOT, sha256


def _request(url: str, start: int | None = None, size: int | None = None) -> bytes:
    headers = {"User-Agent": "TEmBed-Studio-research-artifact/0.1"}
    if start is not None:
        headers["Range"] = f"bytes={start}-{start + size - 1}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as response:
        if start is not None and response.status != 206:
            raise RuntimeError("Source did not honor a bounded Range request; refusing full archive download.")
        data = response.read() if size is None else response.read(size + 1)
    if size is not None and len(data) != size:
        raise RuntimeError(f"Unexpected source byte count: {len(data)} != {size}")
    return data


def fetch_asset(asset: dict, *, offline: bool = False) -> Path:
    path = DATA_ROOT / "raw" / asset["filename"]
    if path.exists() and sha256(path) == asset["sha256"]:
        return path
    if offline:
        raise FileNotFoundError(f"Missing or changed pinned artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if "zip_member" in asset:
        member = asset["zip_member"]
        header = _request(asset["url"], member["header_offset"], 30)
        fields = struct.unpack("<4s5H3I2H", header)
        if fields[0] != b"PK\x03\x04" or fields[3] != 8:
            raise RuntimeError("Expected a deflated ZIP member header")
        name_bytes, extra_bytes = fields[-2:]
        name = _request(asset["url"], member["header_offset"] + 30, name_bytes).decode()
        if name != member["name"]:
            raise RuntimeError("Archive member identity changed")
        start = member["header_offset"] + 30 + name_bytes + extra_bytes
        compressed = _request(asset["url"], start, member["compressed_size"])
        data = zlib.decompress(compressed, -15)
        if zlib.crc32(data) != member["crc32"]:
            raise RuntimeError("Archive member CRC does not match its pin")
    else:
        data = _request(asset["url"])
    if len(data) != asset["bytes"] or hashlib.sha256(data).hexdigest() != asset["sha256"]:
        raise RuntimeError(f"Artifact identity changed for {asset['filename']}; review rather than silently accepting new data.")
    pending = path.with_suffix(path.suffix + ".part")
    pending.write_bytes(data)
    pending.replace(path)
    return path


def acquire(*, offline: bool = False, source_ids: list[str] | None = None) -> dict[str, Path]:
    lock = json.loads((ROOT / "studio_data" / "sources.lock.json").read_text())
    assets = {asset["id"]: asset for asset in lock["assets"]}
    if len(assets) != len(lock["assets"]):
        raise ValueError("Source lock contains duplicate source IDs.")
    selected = list(assets) if source_ids is None else list(dict.fromkeys(source_ids))
    if any(source_id not in assets for source_id in selected):
        raise ValueError("Unknown source ID requested for acquisition.")
    return {source_id: fetch_asset(assets[source_id], offline=offline) for source_id in selected}

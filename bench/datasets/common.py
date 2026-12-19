"""Shared helpers for the bench dataset fetch scripts.

Standard library only. Audio conversion shells out to ffmpeg (no shell, list args).
Every fetch script writes bench/data/<set>/manifest.jsonl with one JSON object per clip.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import subprocess
import sys
import tarfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

BENCH_DIR = Path(__file__).resolve().parent.parent
DATA_ROOT = BENCH_DIR / "data"
USER_AGENT = "subtext-bench-fetch/0.1 (+offline dataset preparation)"
DATASETS_SERVER = "https://datasets-server.huggingface.co"
CHUNK = 1 << 20
TIMEOUT_S = 120

# Key order used in manifest.jsonl (matches the scorecard spec). Unknown keys are dropped.
MANIFEST_KEYS = (
    "id",
    "audio",
    "text",
    "lang",
    "set",
    "accent",
    "target_lang",
    "translation_ref",
    "speech",
)
MANIFEST_REQUIRED = ("id", "audio", "text", "lang", "set")


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def base_parser(description: str, default_set: str) -> argparse.ArgumentParser:
    """Argument parser with the flags every fetch script shares."""
    p = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DATA_ROOT / default_set,
        help="where raw files, audio/ and manifest.jsonl go (default: bench/data/%(default)s)",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="keep a seeded random subset of N clips (default: all)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="print what would be downloaded and converted, then exit 0 without network access",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="seed for deterministic subsetting (default: 0)",
    )
    return p


def subset(items: Sequence[Any], limit: Optional[int], seed: int) -> list[Any]:
    """Deterministic subset. Callers must pass items in a stable order (sorted)."""
    items = list(items)
    if limit is None or limit >= len(items):
        return items
    rng = random.Random(seed)
    picked = sorted(rng.sample(range(len(items)), limit))
    return [items[i] for i in picked]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, sha256: Optional[str] = None) -> Path:
    """Download url to dest. Resumes from dest.part with an HTTP Range request.

    If sha256 is given, the finished file must match it; a mismatch removes the file
    and raises. If sha256 is None, no integrity check is made (log says so).
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        if sha256 is None or sha256_file(dest) == sha256:
            log(f"have {dest}")
            return dest
        log(f"checksum mismatch on {dest}, re-downloading")
        dest.unlink()

    part = dest.with_name(dest.name + ".part")
    start = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    if start:
        req.add_header("Range", f"bytes={start}-")
    log(f"get {url} -> {dest}" + (f" (resume at {start})" if start else ""))
    try:
        resp = urllib.request.urlopen(req, timeout=TIMEOUT_S)
    except urllib.error.HTTPError as err:
        if err.code == 416 and start:  # range past end: .part is already complete
            resp = None
        else:
            raise
    if resp is not None:
        with resp:
            mode = "ab" if (start and resp.status == 206) else "wb"
            with part.open(mode) as fh:
                for block in iter(lambda: resp.read(CHUNK), b""):
                    fh.write(block)

    if sha256 is None:
        log(f"warning: no checksum pinned for {dest.name}; integrity not verified")
    else:
        got = sha256_file(part)
        if got != sha256:
            part.unlink()
            raise RuntimeError(f"sha256 mismatch for {dest.name}: expected {sha256}, got {got}")
    part.replace(dest)
    return dest


def fetch_json(url: str) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        return json.load(resp)


def hf_rows_url(dataset: str, config: str, split: str, offset: int, length: int) -> str:
    query = urllib.parse.urlencode(
        {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length}
    )
    return f"{DATASETS_SERVER}/rows?{query}"


def hf_all_rows(dataset: str, config: str, split: str) -> list[dict]:
    """Page through the Hugging Face datasets-server /rows API (plain JSON over HTTPS).

    Returns the row dicts, each with an extra "_row_idx" key. Audio is referenced by URL
    and is not downloaded here.
    """
    rows: list[dict] = []
    offset = 0
    while True:
        data = fetch_json(hf_rows_url(dataset, config, split, offset, 100))
        batch = data.get("rows", [])
        for item in batch:
            row = dict(item["row"])
            row["_row_idx"] = item.get("row_idx", offset + len(rows))
            rows.append(row)
        offset += len(batch)
        total = data.get("num_rows_total", 0)
        if not batch or offset >= total:
            break
    return rows


def hf_audio_src(value: Any) -> Optional[str]:
    """Pull the downloadable URL out of a datasets-server audio cell (list or dict form)."""
    if isinstance(value, list) and value:
        value = value[0]
    if isinstance(value, dict):
        return value.get("src")
    return None


def url_suffix(url: str, default: str = ".bin") -> str:
    suffix = Path(urllib.parse.urlparse(url).path).suffix
    return suffix if suffix else default


def require_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found on PATH; install it (e.g. apt install ffmpeg / brew install ffmpeg)")


def to_wav16k_mono(src: Path, dst: Path) -> Path:
    """Convert any ffmpeg-readable audio to 16 kHz mono PCM WAV. Skips if dst already exists."""
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".tmp.wav")
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(tmp),
    ]
    subprocess.run(cmd, check=True)
    tmp.replace(dst)
    return dst


def safe_extract_tar(archive: Path, dest: Path) -> None:
    """Extract a tarball, refusing absolute paths, '..' segments, and links."""
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    with tarfile.open(archive, "r:*") as tar:
        members = []
        for m in tar.getmembers():
            name = Path(m.name)
            if name.is_absolute() or ".." in name.parts or m.issym() or m.islnk():
                raise RuntimeError(f"refusing unsafe member in {archive.name}: {m.name}")
            if not (root / name).resolve().is_relative_to(root):
                raise RuntimeError(f"member escapes destination: {m.name}")
            members.append(m)
        if hasattr(tarfile, "data_filter"):
            tar.extractall(dest, members=members, filter="data")
        else:
            tar.extractall(dest, members=members)


def write_manifest(out_dir: Path, rows: Iterable[dict]) -> Path:
    """Write out_dir/manifest.jsonl, one clip per line, keys in MANIFEST_KEYS order.

    "audio" paths are relative to out_dir. Optional keys that are None are omitted.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "manifest.jsonl"
    tmp = path.with_name(path.name + ".tmp")
    count = 0
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            missing = [k for k in MANIFEST_REQUIRED if not row.get(k)]
            if missing:
                raise ValueError(f"manifest row {row.get('id')!r} missing {missing}")
            clean = {k: row[k] for k in MANIFEST_KEYS if row.get(k) is not None}
            fh.write(json.dumps(clean, ensure_ascii=False) + "\n")
            count += 1
    tmp.replace(path)
    log(f"wrote {count} clips to {path}")
    return path


def print_plan(lines: Iterable[str]) -> None:
    for line in lines:
        print(f"[dry-run] {line}")

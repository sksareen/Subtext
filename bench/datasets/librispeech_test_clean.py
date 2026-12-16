#!/usr/bin/env python3
"""Fetch LibriSpeech test-clean (OpenSLR resource 12) into bench/data/librispeech_test_clean/.

Reference text comes from the LibriSpeech/test-clean/**/*.trans.txt files.
Audio is FLAC in the archive; it is converted to 16 kHz mono WAV with ffmpeg.
"""

from __future__ import annotations

import sys
from pathlib import Path

import common

SET = "librispeech_test_clean"
URL = "https://www.openslr.org/resources/12/test-clean.tar.gz"
# Not pinned. Fill in from the OpenSLR checksum list before relying on this download.
SHA256: str | None = None


def main(argv: list[str] | None = None) -> int:
    parser = common.base_parser(__doc__ or "", SET)
    args = parser.parse_args(argv)
    out = args.out_dir
    archive = out / "raw" / "test-clean.tar.gz"
    extracted = out / "raw" / "extracted"

    if args.dry_run:
        common.print_plan(
            [
                f"download {URL} -> {archive} (about 350 MB)",
                f"extract to {extracted} and read LibriSpeech/test-clean/**/*.trans.txt",
                f"keep {args.limit if args.limit is not None else 'all'} utterances (seed={args.seed})",
                f"convert FLAC -> 16 kHz mono WAV under {out / 'audio'}",
                f"write {out / 'manifest.jsonl'}",
            ]
        )
        return 0

    common.require_ffmpeg()
    common.download(URL, archive, sha256=SHA256)
    root = extracted / "LibriSpeech" / "test-clean"
    if not root.is_dir():
        common.safe_extract_tar(archive, extracted)
    if not root.is_dir():
        raise SystemExit(f"expected {root} after extraction")

    items: list[tuple[str, Path, str]] = []
    for trans in sorted(root.rglob("*.trans.txt")):
        for line in trans.read_text(encoding="utf-8").splitlines():
            utt_id, _, text = line.strip().partition(" ")
            if not utt_id:
                continue
            items.append((utt_id, trans.parent / f"{utt_id}.flac", text.strip()))
    items = common.subset(items, args.limit, args.seed)
    common.log(f"{len(items)} utterances selected")

    rows = []
    for utt_id, flac, text in items:
        rel = Path("audio") / f"{utt_id}.wav"
        common.to_wav16k_mono(flac, out / rel)
        rows.append(
            {
                "id": utt_id,
                "audio": rel.as_posix(),
                "text": text,
                "lang": "en",
                "set": SET,
                "accent": "none",
            }
        )
    common.write_manifest(out, rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Convert a local copy of L2-ARCTIC (non-native English speakers) into the bench manifest.

L2-ARCTIC needs a request form, so this script does not download anything. Point --source-dir
at an already-extracted copy. Layout expected:
    <source>/<SPEAKER>/wav/arctic_aNNNN.wav
    <source>/<SPEAKER>/transcript/arctic_aNNNN.txt

Accent label = the speaker's L1, read from the speaker table in the corpus README. The README
parser looks for a speaker ID (three capitals) and one of the six L1 names on the same line.
If it cannot find a speaker, pass --speaker-table CSV (columns: speaker,l1) to override.
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import common

SET = "l2_arctic"
L1_NAMES = ("Arabic", "Chinese", "Hindi", "Korean", "Spanish", "Vietnamese")
SPEAKER_RE = re.compile(r"\b([A-Z]{3})\b")


def load_speaker_table(source: Path, override: Path | None) -> dict[str, str]:
    table: dict[str, str] = {}
    if override is not None:
        with override.open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                table[row["speaker"].strip()] = row["l1"].strip()
        return table
    readmes = sorted(p for p in source.iterdir() if p.is_file() and p.name.lower().startswith("readme"))
    for readme in readmes:
        for line in readme.read_text(encoding="utf-8", errors="replace").splitlines():
            spk = SPEAKER_RE.search(line)
            l1 = next((name for name in L1_NAMES if name.lower() in line.lower()), None)
            if spk and l1:
                table.setdefault(spk.group(1), l1)
    return table


def speaker_dirs(source: Path) -> list[Path]:
    return sorted(p for p in source.iterdir() if (p / "wav").is_dir() and (p / "transcript").is_dir())


def main(argv: list[str] | None = None) -> int:
    parser = common.base_parser(__doc__ or "", SET)
    parser.add_argument("--source-dir", type=Path, required=True, help="already-downloaded L2-ARCTIC root")
    parser.add_argument("--speaker-table", type=Path, default=None, help="optional CSV (speaker,l1) override")
    args = parser.parse_args(argv)
    out = args.out_dir
    source: Path = args.source_dir

    if args.dry_run:
        spk = speaker_dirs(source) if source.is_dir() else []
        common.print_plan(
            [
                f"read utterances from {source} (found {len(spk)} speaker dirs)",
                f"accent = L1 from README table; keep {args.limit if args.limit is not None else 'all'} (seed={args.seed})",
                f"convert wav to 16 kHz mono under {out / 'audio'}",
                f"write {out / 'manifest.jsonl'}",
            ]
        )
        return 0

    if not source.is_dir():
        raise SystemExit(f"--source-dir not found: {source}")
    common.require_ffmpeg()
    table = load_speaker_table(source, args.speaker_table)
    if not table:
        common.log("warning: no speaker-to-L1 table found; accent will be 'unknown'")

    items: list[tuple[str, Path, Path]] = []
    for spk_dir in speaker_dirs(source):
        for txt in sorted((spk_dir / "transcript").glob("*.txt")):
            wav = spk_dir / "wav" / f"{txt.stem}.wav"
            if wav.exists():
                items.append((spk_dir.name, wav, txt))
    items = common.subset(items, args.limit, args.seed)
    common.log(f"{len(items)} utterances selected")

    rows = []
    for spk, wav, txt in items:
        clip_id = f"{spk}-{wav.stem}"
        rel = Path("audio") / spk / f"{wav.stem}.wav"
        text = " ".join(txt.read_text(encoding="utf-8", errors="replace").split())
        if not text:
            common.log(f"skip {clip_id}: empty transcript")
            continue
        common.to_wav16k_mono(wav, out / rel)
        rows.append(
            {
                "id": clip_id,
                "audio": rel.as_posix(),
                "text": text,
                "lang": "en",
                "set": SET,
                "accent": table.get(spk, "unknown"),
            }
        )
    common.write_manifest(out, rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())

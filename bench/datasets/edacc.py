#!/usr/bin/env python3
"""Fetch the EdAcc test split (Edinburgh International Accents of English Corpus).

Source: Hugging Face dataset "edinburghcstr/edacc". Metadata and audio URLs come from the
datasets-server /rows API over plain HTTPS, so no parquet reader is needed. Each row's accent
label is kept in the manifest "accent" field.

Field names are read defensively (text / normalized_text / raw_text; accent). Check them with
--dry-run against the live dataset before a full run.
"""

from __future__ import annotations

import sys
from pathlib import Path

import common

SET = "edacc"
DATASET = "edinburghcstr/edacc"
SPLIT = "test"
TEXT_KEYS = ("text", "normalized_text", "raw_text")


def main(argv: list[str] | None = None) -> int:
    parser = common.base_parser(__doc__ or "", SET)
    parser.add_argument("--config", default="default", help="datasets-server config name (default: %(default)s)")
    args = parser.parse_args(argv)
    out = args.out_dir

    if args.dry_run:
        common.print_plan(
            [
                f"page metadata: {common.hf_rows_url(DATASET, args.config, SPLIT, 0, 100)} (and following offsets)",
                f"keep {args.limit if args.limit is not None else 'all'} rows (seed={args.seed})",
                f"download audio URLs into {out / 'raw'}",
                f"convert to 16 kHz mono WAV under {out / 'audio'}",
                f"write {out / 'manifest.jsonl'}",
            ]
        )
        return 0

    common.require_ffmpeg()
    rows_meta = common.hf_all_rows(DATASET, args.config, SPLIT)
    if not rows_meta:
        raise SystemExit(f"no rows returned for {DATASET} config={args.config} split={SPLIT}")
    rows_meta.sort(key=lambda r: r["_row_idx"])
    chosen = common.subset(rows_meta, args.limit, args.seed)
    common.log(f"{len(chosen)} of {len(rows_meta)} rows selected")

    manifest = []
    for row in chosen:
        clip_id = f"edacc-{SPLIT}-{row['_row_idx']:06d}"
        src = common.hf_audio_src(row.get("audio"))
        if not src:
            common.log(f"skip {clip_id}: no audio URL")
            continue
        text = next((str(row[k]).strip() for k in TEXT_KEYS if row.get(k)), "")
        if not text:
            common.log(f"skip {clip_id}: no reference text")
            continue
        raw = common.download(src, out / "raw" / f"{clip_id}{common.url_suffix(src)}")
        rel = Path("audio") / f"{clip_id}.wav"
        common.to_wav16k_mono(raw, out / rel)
        accent = str(row.get("accent") or "unknown").strip()
        manifest.append(
            {
                "id": clip_id,
                "audio": rel.as_posix(),
                "text": text,
                "lang": "en",
                "set": SET,
                "accent": accent,
            }
        )
    common.write_manifest(out, manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())

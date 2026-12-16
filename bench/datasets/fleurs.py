#!/usr/bin/env python3
"""Fetch the Google FLEURS test split for our launch languages.

Source: Hugging Face dataset "google/fleurs", one config per language, read through the
datasets-server /rows API (plain JSON). Reference text is raw_transcription (cased, with
punctuation); the normalized "transcription" column is used only if raw is missing.
--limit applies per language. Each manifest row's "lang" is the short code (en, es, zh, ...).
"""

from __future__ import annotations

import sys
from pathlib import Path

import common

SET = "fleurs"
DATASET = "google/fleurs"
SPLIT = "test"
DEFAULT_LANGS = (
    "en_us",
    "es_419",
    "fr_fr",
    "de_de",
    "ja_jp",
    "cmn_hans_cn",
    "ko_kr",
    "hi_in",
    "pt_br",
    "it_it",
)
SHORT = {
    "en_us": "en",
    "es_419": "es",
    "fr_fr": "fr",
    "de_de": "de",
    "ja_jp": "ja",
    "cmn_hans_cn": "zh",
    "ko_kr": "ko",
    "hi_in": "hi",
    "pt_br": "pt",
    "it_it": "it",
}


def short_code(config: str) -> str:
    return SHORT.get(config, config.split("_")[0])


def main(argv: list[str] | None = None) -> int:
    parser = common.base_parser(__doc__ or "", SET)
    parser.add_argument(
        "--langs",
        nargs="+",
        default=list(DEFAULT_LANGS),
        help="FLEURS config names, space or comma separated (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    out = args.out_dir
    langs = [c for token in args.langs for c in token.split(",") if c]

    if args.dry_run:
        plan = [f"{lang}: {common.hf_rows_url(DATASET, lang, SPLIT, 0, 100)} (all pages)" for lang in langs]
        plan.append(f"keep {args.limit if args.limit is not None else 'all'} rows per language (seed={args.seed})")
        plan.append(f"download audio into {out / 'raw'}, convert to 16 kHz mono WAV under {out / 'audio'}")
        plan.append(f"write {out / 'manifest.jsonl'}")
        common.print_plan(plan)
        return 0

    common.require_ffmpeg()
    manifest = []
    for config in langs:
        lang = short_code(config)
        rows = common.hf_all_rows(DATASET, config, SPLIT)
        rows.sort(key=lambda r: r["_row_idx"])
        chosen = common.subset(rows, args.limit, args.seed)
        common.log(f"{config}: {len(chosen)} of {len(rows)} rows selected")
        for row in chosen:
            clip_id = f"{config}-{row['_row_idx']:06d}"
            src = common.hf_audio_src(row.get("audio"))
            text = str(row.get("raw_transcription") or row.get("transcription") or "").strip()
            if not src or not text:
                common.log(f"skip {clip_id}: missing audio or text")
                continue
            raw = common.download(src, out / "raw" / config / f"{clip_id}{common.url_suffix(src)}")
            rel = Path("audio") / lang / f"{clip_id}.wav"
            common.to_wav16k_mono(raw, out / rel)
            manifest.append(
                {
                    "id": clip_id,
                    "audio": rel.as_posix(),
                    "text": text,
                    "lang": lang,
                    "set": SET,
                }
            )
    common.write_manifest(out, manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())

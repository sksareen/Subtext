#!/usr/bin/env python3
"""Build speech-translation clips from CoVoST 2 (X->en and en->X pairs).

Common Voice audio needs a manual download, so this script does not fetch audio. Provide:
  --cv-dir   Common Voice release folder that holds the clips (clips/ or the folder itself)
  --tsv-dir  folder with the CoVoST 2 TSVs, named covost_v2.<src>_<tgt>.<split>.tsv
             (default: --cv-dir)

Manifest rows: "text" is the source-language transcript, "translation_ref" the target-language
translation, "lang" the source language and "target_lang" the target. For en->X pairs "lang" is "en".

Column names in the TSVs are detected from a list of candidates, since they have varied between
CoVoST releases. Run --dry-run to see the header that was found for each file.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Optional

import common

SET = "covost2"
DEFAULT_PAIRS = (
    "fr_en",
    "de_en",
    "es_en",
    "it_en",
    "pt_en",
    "ja_en",
    "zh-CN_en",
    "en_de",
    "en_ja",
    "en_zh-CN",
)
AUDIO_COLS = ("path", "audio", "file", "clip", "id")
SRC_TEXT_COLS = ("sentence", "transcription", "src_text", "source")
TGT_TEXT_COLS = ("translation", "tgt_text", "target", "target_text")
SHORT = {"zh-CN": "zh", "sv-SE": "sv"}


def short_code(code: str) -> str:
    return SHORT.get(code, code)


def pick_col(header: list[str], candidates: tuple[str, ...]) -> Optional[str]:
    for name in candidates:
        if name in header:
            return name
    return None


def tsv_path(tsv_dir: Path, pair: str, split: str) -> Path:
    return tsv_dir / f"covost_v2.{pair}.{split}.tsv"


def clip_file(cv_dir: Path, name: str) -> Optional[Path]:
    name = name.strip()
    if not Path(name).suffix:
        name += ".mp3"
    for candidate in (cv_dir / "clips" / name, cv_dir / name):
        if candidate.exists():
            return candidate
    return None


def main(argv: list[str] | None = None) -> int:
    parser = common.base_parser(__doc__ or "", SET)
    parser.add_argument("--cv-dir", type=Path, required=True, help="Common Voice folder with the clips")
    parser.add_argument("--tsv-dir", type=Path, default=None, help="folder with CoVoST TSVs (default: --cv-dir)")
    parser.add_argument("--split", default="test", help="CoVoST split to read (default: %(default)s)")
    parser.add_argument(
        "--pairs",
        nargs="+",
        default=list(DEFAULT_PAIRS),
        help="pairs as src_tgt, space or comma separated (default: launch languages to/from en)",
    )
    args = parser.parse_args(argv)
    out = args.out_dir
    tsv_dir = args.tsv_dir or args.cv_dir
    pairs = [p for token in args.pairs for p in token.split(",") if p]

    if args.dry_run:
        plan = []
        for pair in pairs:
            path = tsv_path(tsv_dir, pair, args.split)
            plan.append(f"{pair}: read {path} ({'present' if path.exists() else 'MISSING, will skip'})")
        plan.append(f"audio from {args.cv_dir} (clips/), convert to 16 kHz mono WAV under {out / 'audio'}")
        plan.append(f"keep {args.limit if args.limit is not None else 'all'} rows per pair (seed={args.seed})")
        plan.append(f"write {out / 'manifest.jsonl'}")
        common.print_plan(plan)
        for pair in pairs:
            path = tsv_path(tsv_dir, pair, args.split)
            if path.exists():
                with path.open(encoding="utf-8", newline="") as fh:
                    header = next(csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE), [])
                common.print_plan(
                    [
                        f"{pair} header: {header}",
                        f"  audio col={pick_col(header, AUDIO_COLS)} "
                        f"src col={pick_col(header, SRC_TEXT_COLS)} "
                        f"tgt col={pick_col(header, TGT_TEXT_COLS)}",
                    ]
                )
        return 0

    common.require_ffmpeg()
    manifest = []
    for pair in pairs:
        src, _, tgt = pair.partition("_")
        if not tgt or (src != "en" and tgt != "en") or (src == "en" and tgt == "en"):
            raise SystemExit(f"pair must be X_en or en_X, got {pair!r}")
        path = tsv_path(tsv_dir, pair, args.split)
        if not path.exists():
            common.log(f"skip {pair}: {path} not found")
            continue
        with path.open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)
            header = reader.fieldnames or []
            audio_col = pick_col(header, AUDIO_COLS)
            src_col = pick_col(header, SRC_TEXT_COLS)
            tgt_col = pick_col(header, TGT_TEXT_COLS)
            if not (audio_col and src_col and tgt_col):
                raise SystemExit(f"{path.name}: could not find audio/source/target columns in {header}")
            rows = [r for r in reader if r.get(audio_col) and r.get(tgt_col)]
        rows.sort(key=lambda r: r[audio_col])
        chosen = common.subset(rows, args.limit, args.seed)
        common.log(f"{pair}: {len(chosen)} of {len(rows)} rows selected")

        lang_src = short_code(src)
        lang_tgt = short_code(tgt)
        for row in chosen:
            stem = Path(row[audio_col].strip()).stem
            clip_id = f"covost2-{pair}-{stem}"
            source_file = clip_file(args.cv_dir, row[audio_col])
            text = row[src_col].strip()
            if source_file is None or not text:
                common.log(f"skip {clip_id}: missing clip or text")
                continue
            rel = Path("audio") / pair / f"{stem}.wav"
            common.to_wav16k_mono(source_file, out / rel)
            manifest.append(
                {
                    "id": clip_id,
                    "audio": rel.as_posix(),
                    "text": text,
                    "lang": lang_src,
                    "set": SET,
                    "target_lang": lang_tgt,
                    "translation_ref": row[tgt_col].strip(),
                }
            )
    common.write_manifest(out, manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())

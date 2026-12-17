#!/usr/bin/env python3
"""Build a text-only parallel translation set from Google FLEURS (n-way parallel).

FLEURS test rows for different languages share the same sentence "id", so we join the
launch languages on it and sample pairs: en -> X for the 9 other languages plus X -> en.
Only text is used (raw_transcription). Text comes from the dataset's per-language test.tsv
(a few hundred KB each). The datasets-server /rows API is NOT used: for google/fleurs it
fails with "Scan size limit exceeded" (the audio columns are too large), even at length=10.

Output: bench/data/fleurs_mt/pairs.jsonl, one object per line:
  {"id": "<fleurs id>", "src_lang": "en", "tgt_lang": "es", "src": "...", "ref": "..."}
Language codes are our short codes (en es fr de ja zh ko hi pt it).
--limit means sentences per direction (default 50, seeded). The output is shuffled
(seeded) so that `subtext-bench translate --limit N` samples across directions.
"""

from __future__ import annotations

import json
import random
import sys
import urllib.request

import common
from fleurs import DEFAULT_LANGS, SPLIT, short_code

SET = "fleurs_mt"
TSV_URL = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/{config}/{split}.tsv"


def fetch_tsv(config: str) -> dict[str, str]:
    """id -> raw_transcription. TSV columns: id, file, raw_transcription, transcription, ..."""
    req = urllib.request.Request(TSV_URL.format(config=config, split=SPLIT), headers={"User-Agent": common.USER_AGENT})
    with urllib.request.urlopen(req, timeout=common.TIMEOUT_S) as resp:
        body = resp.read().decode("utf-8")
    by_id: dict[str, str] = {}
    for line in body.splitlines():
        cols = line.split("\t")
        if len(cols) >= 3 and cols[0].isdigit() and cols[2].strip():
            by_id.setdefault(cols[0], cols[2].strip())
    return by_id
PER_DIRECTION = 50


def main(argv: list[str] | None = None) -> int:
    parser = common.base_parser(__doc__ or "", SET)
    args = parser.parse_args(argv)
    per_dir = args.limit if args.limit is not None else PER_DIRECTION
    out = args.out_dir

    if args.dry_run:
        plan = [f"{c}: {TSV_URL.format(config=c, split=SPLIT)}" for c in DEFAULT_LANGS]
        plan.append(f"join on FLEURS id, sample {per_dir} sentences per direction (en->X and X->en, seed={args.seed})")
        plan.append(f"write {out / 'pairs.jsonl'}")
        common.print_plan(plan)
        return 0

    text: dict[str, dict[str, str]] = {}  # short lang -> id -> text
    for config in DEFAULT_LANGS:
        lang = short_code(config)
        by_id = fetch_tsv(config)
        text[lang] = by_id
        common.log(f"{config}: {len(by_id)} sentences")

    common_ids = sorted(set.intersection(*(set(d) for d in text.values())), key=int)
    common.log(f"{len(common_ids)} sentence ids present in all languages")

    pairs = []
    for lang in text:
        if lang == "en":
            continue
        for src, tgt in (("en", lang), (lang, "en")):
            for sid in common.subset(common_ids, per_dir, args.seed + sum(map(ord, src + tgt))):
                pairs.append(
                    {"id": sid, "src_lang": src, "tgt_lang": tgt, "src": text[src][sid], "ref": text[tgt][sid]}
                )
    random.Random(args.seed).shuffle(pairs)

    out.mkdir(parents=True, exist_ok=True)
    path = out / "pairs.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for p in pairs:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    common.log(f"wrote {len(pairs)} pairs to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

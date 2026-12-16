# Bench datasets

Fetch scripts for the Subtext evaluation sets. Each script writes into `bench/data/<set>/`
(gitignored) and produces `manifest.jsonl`, one clip per line:

```json
{"id": "...", "audio": "audio/<id>.wav", "text": "reference transcript", "lang": "en", "set": "<set>", "accent": "...", "target_lang": "...", "translation_ref": "...", "speech": [[0.0, 3.2]]}
```

`audio` is relative to the set's directory. Audio is converted to 16 kHz mono WAV with `ffmpeg`,
which must be on `PATH`. Optional keys are omitted when they do not apply.

Every script accepts:

| Flag | Meaning |
| --- | --- |
| `--out-dir DIR` | Output root (default `bench/data/<set>`) |
| `--limit N` | Keep a seeded random subset of N clips (per language or pair where relevant) |
| `--seed S` | Seed for the subset (default 0) |
| `--dry-run` | Print the plan and exit 0. No network, no writes |

Run from the repository root, for example:

```sh
python3 bench/datasets/librispeech_test_clean.py --limit 50 --dry-run
python3 bench/datasets/fleurs.py --langs en_us fr_fr --limit 20
```

## Sets

Sizes and licences below come from memory of the upstream dataset cards and are not verified
here. Items marked "check" must be confirmed on the source page before the data is redistributed
or the results are published.

| Set | Script | What it measures in the scorecard | Size (test split) | Licence | How to get it | Terms of use |
| --- | --- | --- | --- | --- | --- | --- |
| `librispeech_test_clean` | `librispeech_test_clean.py` | English ASR accuracy on clean read speech (WER baseline for caption text) | 2,620 utterances, about 5.4 h, archive about 350 MB | CC BY 4.0 (check) | Downloaded automatically from openslr.org resource 12 | Attribution required. No checksum is pinned in the script yet |
| `edacc` | `edacc.py` | English ASR and caption quality across accents (non-native and regional) | Check: dataset card for the test split size | check | Downloaded automatically from Hugging Face `edinburghcstr/edacc` through the datasets-server API | Check the dataset card. Speaker-level accent labels are kept in `accent` |
| `l2_arctic` | `l2_arctic.py` | English ASR on non-native speech for six L1 groups (Arabic, Chinese, Hindi, Korean, Spanish, Vietnamese) | 24 speakers, about 150 utterances each (check) | CC BY-NC 4.0 (check) | Request access from the L2-ARCTIC site, download, extract, then pass `--source-dir` | Non-commercial use, no redistribution. The script does not download the corpus |
| `fleurs` | `fleurs.py` | Multilingual ASR (WER per language) for the launch languages | About 600 utterances per language (check) | CC BY 4.0 (check) | Downloaded automatically from Hugging Face `google/fleurs`, one config per language | Attribution required (check) |
| `covost2` | `covost2.py` | Speech translation (BLEU or COMET) in both directions: X to en and en to X | Varies by pair; test split (check) | Common Voice audio: CC0. CoVoST 2 text: check | Common Voice audio: manual download from commonvoice.mozilla.org. CoVoST 2 TSVs: from the CoVoST repository. Pass `--cv-dir` and `--tsv-dir` | Common Voice terms apply to the audio. Check the CoVoST 2 licence before redistribution |

### Notes on the scripts

- `librispeech_test_clean.py`: the reference text is taken from the `*.trans.txt` files in the archive.
- `edacc.py`: metadata is paged through `/rows` as JSON. Field names (`text`, `normalized_text`,
  `raw_text`, `accent`) are read defensively, so run `--dry-run` against the live dataset first.
  The config name defaults to `default` and can be changed with `--config`.
- `l2_arctic.py`: the accent label comes from the speaker table in the corpus README. Use
  `--speaker-table` (CSV with `speaker,l1`) if the README layout does not parse.
- `fleurs.py`: uses `raw_transcription` as the reference. The default languages are the launch set
  (`en_us es_419 fr_fr de_de ja_jp cmn_hans_cn ko_kr hi_in pt_br it_it`). Short codes map to
  `en es fr de ja zh ko hi pt it`.
- `covost2.py`: TSV column names are detected from a list of candidates. Run `--dry-run` to see
  which columns were found. Pairs missing from the TSV folder are skipped with a message.
  The default pairs are the launch languages to and from English. CoVoST 2 has no Korean or Hindi
  pairs, so those languages are not covered by this set.

## Not yet pinned

No SHA-256 checksums are pinned in the scripts. `download()` in `common.py` supports them. Add them
once the files have been fetched and checked against the source's published checksums.

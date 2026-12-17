"""Subtext v0.1 live pipeline: system audio -> whisper.cpp -> NLLB-200 -> Subtext caption window.

Everything runs on this machine. Start it with demo/live/run.sh (see demo/live/README.md).
Reads 16 kHz mono f32 audio from the ears-stream example, transcribes fixed chunks with a local
whisper-server, translates with NLLB-200 (CTranslate2, int8) into the language named in
$SUBTEXT_HOME/target_lang, and appends one JSON line per caption to $SUBTEXT_HOME/feed.jsonl,
which the caption window tails.
"""

import io
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
import wave
from queue import Queue

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STREAM = os.path.join(REPO, "target/release/examples/ears-stream")
HOME = os.path.expanduser(os.environ.get("SUBTEXT_HOME", "~/.subtext"))
MODELS = os.path.expanduser(os.environ.get("SUBTEXT_MODELS", os.path.join(HOME, "models")))
FEED = os.path.join(HOME, "feed.jsonl")
LANG_FILE = os.path.join(HOME, "target_lang")
SRC_FILE = os.path.join(HOME, "source_lang")
WHISPER = os.environ.get("WHISPER_URL", "http://127.0.0.1:8178/inference")
DEFAULT_LANG = "spa_Latn"
CHUNK_S = float(os.environ.get("CHUNK_S", "4"))
SR = 16000


def _read(path, default):
    try:
        return open(path).read().strip() or default
    except OSError:
        return default


def target():
    """NLLB code of the language picked in the caption window's menu (re-read every caption)."""
    return _read(LANG_FILE, DEFAULT_LANG)


def source():
    """Whisper code of the spoken language, or "auto" to detect it per caption."""
    return _read(SRC_FILE, "auto")


# Whisper language code -> NLLB-200 code, for the languages whisper detects well.
NLLB = {
    "en": "eng_Latn", "es": "spa_Latn", "hi": "hin_Deva", "fr": "fra_Latn", "de": "deu_Latn",
    "it": "ita_Latn", "pt": "por_Latn", "ja": "jpn_Jpan", "ko": "kor_Hang", "zh": "zho_Hans",
    "ar": "arb_Arab", "ru": "rus_Cyrl", "tr": "tur_Latn", "nl": "nld_Latn", "pl": "pol_Latn",
    "uk": "ukr_Cyrl", "vi": "vie_Latn", "id": "ind_Latn", "th": "tha_Thai", "bn": "ben_Beng",
    "ur": "urd_Arab", "ta": "tam_Taml", "te": "tel_Telu", "mr": "mar_Deva", "gu": "guj_Gujr",
    "pa": "pan_Guru", "fa": "pes_Arab", "he": "heb_Hebr", "el": "ell_Grek", "sv": "swe_Latn",
    "da": "dan_Latn", "no": "nob_Latn", "fi": "fin_Latn", "cs": "ces_Latn", "ro": "ron_Latn",
    "hu": "hun_Latn", "ms": "zsm_Latn", "tl": "tgl_Latn", "sw": "swh_Latn", "ca": "cat_Latn",
}

NOISE = re.compile(r"\*[^*]*\*|\[[^\]]*\]|\([^)]*\)|[♪♫¶]")
JUNK = {"", "music", "music.", "you", "thank you.", "thanks for watching!", "bye.", "."}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def wav_bytes(samples):
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm)
    return buf.getvalue()


def transcribe(samples, prompt="", language="auto"):
    """Returns (text, whisper language code)."""
    boundary = uuid.uuid4().hex
    parts = []
    for k, v in (("response_format", "verbose_json"), ("temperature", "0"), ("prompt", prompt), ("language", language)):
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n'
        f"Content-Type: audio/wav\r\n\r\n".encode() + wav_bytes(samples) + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())
    req = urllib.request.Request(
        WHISPER, data=b"".join(parts), headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        d = json.load(r)
    text = " ".join(NOISE.sub(" ", d.get("text", "")).split())
    lang = d.get("language") or language
    lang = LANG_NAMES.get(lang, lang)
    if not re.search(r"[^\W\d_]{2}", text) or text.lower() in JUNK:
        return "", lang
    return text, lang


# whisper-server reports full names ("spanish"); map them back to codes.
LANG_NAMES = {
    "english": "en", "spanish": "es", "hindi": "hi", "french": "fr", "german": "de", "italian": "it",
    "portuguese": "pt", "japanese": "ja", "korean": "ko", "chinese": "zh", "arabic": "ar",
    "russian": "ru", "turkish": "tr", "dutch": "nl", "polish": "pl", "ukrainian": "uk",
    "vietnamese": "vi", "indonesian": "id", "thai": "th", "bengali": "bn", "urdu": "ur", "tamil": "ta",
    "telugu": "te", "marathi": "mr", "gujarati": "gu", "punjabi": "pa", "persian": "fa", "hebrew": "he",
    "greek": "el", "swedish": "sv", "danish": "da", "norwegian": "no", "finnish": "fi", "czech": "cs",
    "romanian": "ro", "hungarian": "hu", "malay": "ms", "tagalog": "tl", "swahili": "sw", "catalan": "ca",
}


def load_translator():
    import ctranslate2
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
    tr = ctranslate2.Translator(os.path.join(MODELS, "nllb-600m-ct2"), device="cpu", compute_type="int8")

    def translate(text, tgt=DEFAULT_LANG, src_lang="eng_Latn"):
        # NLLB tends to drop later sentences of a multi-sentence input, so translate each one.
        tok.src_lang = src_lang
        parts = [p for p in re.split(r"(?<=[.!?。！？])\s+", text) if p.strip()] or [text]
        batch = [tok.convert_ids_to_tokens(tok.encode(p)) for p in parts]
        res = tr.translate_batch(batch, target_prefix=[[tgt]] * len(batch), beam_size=2, max_decoding_length=200)
        outs = [tok.decode(tok.convert_tokens_to_ids(r.hypotheses[0][1:]), skip_special_tokens=True) for r in res]
        return " ".join(outs)

    return translate


def main():
    translate = load_translator()
    log("translator ready:", translate("Hello, how are you?"))
    open(FEED, "a").close()
    feed = open(FEED, "a", buffering=1)
    q: Queue = Queue(maxsize=3)

    proc = subprocess.Popen([STREAM] + sys.argv[1:], stdout=subprocess.PIPE)

    def reader():
        need = int(CHUNK_S * SR) * 4
        while True:
            data = proc.stdout.read(need)
            if not data:
                q.put(None)
                return
            chunk = np.frombuffer(data, dtype="<f4")
            if q.full():
                q.get_nowait()  # drop the oldest to stay live
            q.put(chunk)

    threading.Thread(target=reader, daemon=True).start()
    uid, prompt, silent = 0, "", 0
    while True:
        chunk = q.get()
        if chunk is None:
            log("capture ended")
            return
        peak = float(np.abs(chunk).max()) if len(chunk) else 0.0
        if peak < 0.01:
            silent += 1
            if silent in (1, 5) or silent % 15 == 0:
                log(f"silent audio (peak {peak:.4f}). If it never changes, grant System Audio Recording to Terminal.")
            continue
        silent = 0
        t0 = time.time()
        text, lang = transcribe(chunk, prompt, source())
        t1 = time.time()
        if not text:
            log(f"(no words, peak {peak:.2f})")
            continue
        tgt, src = target(), NLLB.get(lang)
        uid += 1
        prompt = text[-200:]
        if src == tgt:
            # Already in the target language: show it as the caption, no original line.
            rec = {"id": uid, "original": "", "translation": text, "final": True}
            out = "(same language)"
        elif src is None:
            rec = {"id": uid, "original": "", "translation": text, "final": True}
            out = f"(no translator for '{lang}')"
        else:
            out = translate(text, tgt, src)
            rec = {"id": uid, "original": text, "translation": out, "final": True}
        t2 = time.time()
        feed.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log(f"[{lang}->{tgt} asr {t1 - t0:.1f}s, mt {t2 - t1:.1f}s] {text}  ->  {out}")


if __name__ == "__main__":
    main()

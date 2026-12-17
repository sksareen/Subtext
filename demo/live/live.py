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
WHISPER = os.environ.get("WHISPER_URL", "http://127.0.0.1:8178/inference")
DEFAULT_LANG = "spa_Latn"
CHUNK_S = float(os.environ.get("CHUNK_S", "4"))
SR = 16000


def target():
    """NLLB code of the language picked in the caption window's menu (re-read every caption)."""
    try:
        return open(LANG_FILE).read().strip() or DEFAULT_LANG
    except OSError:
        return DEFAULT_LANG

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


def transcribe(samples, prompt=""):
    boundary = uuid.uuid4().hex
    parts = []
    for k, v in (("response_format", "json"), ("temperature", "0"), ("prompt", prompt)):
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
        text = json.load(r).get("text", "")
    text = " ".join(NOISE.sub(" ", text).split())
    if not re.search(r"[A-Za-z]{2}", text):
        return ""
    return "" if text.lower() in JUNK else text


def load_translator():
    import ctranslate2
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M", src_lang="eng_Latn")
    tr = ctranslate2.Translator(os.path.join(MODELS, "nllb-600m-ct2"), device="cpu", compute_type="int8")

    def translate(text, tgt=DEFAULT_LANG):
        src = tok.convert_ids_to_tokens(tok.encode(text))
        res = tr.translate_batch([src], target_prefix=[[tgt]], beam_size=2, max_decoding_length=200)
        out = res[0].hypotheses[0][1:]
        return tok.decode(tok.convert_tokens_to_ids(out), skip_special_tokens=True)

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
        text = transcribe(chunk, prompt)
        t1 = time.time()
        if not text:
            log(f"(no words, peak {peak:.2f})")
            continue
        out = translate(text, target())
        t2 = time.time()
        uid += 1
        prompt = text[-200:]
        feed.write(json.dumps({"id": uid, "original": text, "translation": out, "final": True}, ensure_ascii=False) + "\n")
        log(f"[asr {t1 - t0:.1f}s, mt {t2 - t1:.1f}s] {text}  ->  {out}")


if __name__ == "__main__":
    main()

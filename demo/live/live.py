"""Subtext live pipeline: system audio -> Silero VAD -> streaming ASR -> NLLB-200 -> caption window.

Everything runs on this machine. Start it with demo/live/run.sh (see demo/live/README.md).

v0.2 is built for latency. Instead of fixed 4 s chunks it:
- gates speech with Silero VAD and finalizes each utterance at the first pause (0.35 s),
- re-decodes the utterance in progress every DECODE_MS and shows it as a draft caption,
- runs speech on Parakeet TDT 0.6B v3 (sherpa-onnx, int8) for its 25 European languages, and on
  the local whisper-server for every other language,
- translates on its own thread, newest draft first, so speech never waits for translation.

Captions are JSON lines appended to $SUBTEXT_HOME/feed.jsonl, which the caption window tails.
A draft and its final share an id; the window replaces the draft in place.
"""

import io
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
import wave
from bisect import bisect_left
from collections import deque

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STREAM = os.path.join(REPO, "target/release/examples/ears-stream")
HOME = os.path.expanduser(os.environ.get("SUBTEXT_HOME", "~/.subtext"))
MODELS = os.path.expanduser(os.environ.get("SUBTEXT_MODELS", os.path.join(HOME, "models")))
FEED = os.path.join(HOME, "feed.jsonl")
LANG_FILE = os.path.join(HOME, "target_lang")
SRC_FILE = os.path.join(HOME, "source_lang")
WHISPER = os.environ.get("WHISPER_URL", "http://127.0.0.1:8178/inference")
PARAKEET = os.path.join(MODELS, "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8")
SILERO = os.path.join(MODELS, "silero_vad.onnx")
NLLB_DIR = os.path.join(MODELS, "nllb-600m-ct2")
DEFAULT_LANG = "spa_Latn"
SR = 16000

DECODE_MS = int(os.environ.get("DECODE_MS", "400"))  # draft re-decode cadence
MIN_SILENCE_S = float(os.environ.get("MIN_SILENCE_S", "0.35"))  # pause that ends an utterance
MAX_UTT_S = float(os.environ.get("MAX_UTT_S", "8"))  # force a final on long monologues
COMMIT_AFTER_S = float(os.environ.get("COMMIT_AFTER_S", "2.5"))  # lock words once the window is this long
HOLD_BACK_S = 1.0
CTX_S = 0.6  # locked audio decoded again in front of the unlocked part  # never lock words from the last second of audio
LID_AT_S = 1.5  # spoken-language check after this much speech (auto mode)
PAD_S = 0.15  # audio kept around each speech segment
THREADS = int(os.environ.get("ASR_THREADS", "4"))


def _read(path, default):
    try:
        return open(path).read().strip() or default
    except OSError:
        return default


def target():
    """NLLB code of the language picked in the caption window's menu (re-read every caption)."""
    return _read(LANG_FILE, DEFAULT_LANG)


def source():
    """Whisper code of the spoken language, or "auto" to detect it per utterance."""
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
    "bg": "bul_Cyrl", "hr": "hrv_Latn", "et": "est_Latn", "lv": "lvs_Latn", "lt": "lit_Latn",
    "mt": "mlt_Latn", "sk": "slk_Latn", "sl": "slv_Latn",
}

# Languages Parakeet TDT 0.6B v3 transcribes. Everything else goes to whisper.
PARAKEET_LANGS = {
    "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu", "it", "lv", "lt", "mt",
    "pl", "pt", "ro", "sk", "sl", "es", "sv", "ru", "uk",
}

# whisper-server reports full names ("spanish"); map them back to codes.
LANG_NAMES = {
    "english": "en", "spanish": "es", "hindi": "hi", "french": "fr", "german": "de", "italian": "it",
    "portuguese": "pt", "japanese": "ja", "korean": "ko", "chinese": "zh", "arabic": "ar",
    "russian": "ru", "turkish": "tr", "dutch": "nl", "polish": "pl", "ukrainian": "uk",
    "vietnamese": "vi", "indonesian": "id", "thai": "th", "bengali": "bn", "urdu": "ur", "tamil": "ta",
    "telugu": "te", "marathi": "mr", "gujarati": "gu", "punjabi": "pa", "persian": "fa", "hebrew": "he",
    "greek": "el", "swedish": "sv", "danish": "da", "norwegian": "no", "finnish": "fi", "czech": "cs",
    "romanian": "ro", "hungarian": "hu", "malay": "ms", "tagalog": "tl", "swahili": "sw", "catalan": "ca",
    "bulgarian": "bg", "croatian": "hr", "estonian": "et", "latvian": "lv", "lithuanian": "lt",
    "maltese": "mt", "slovak": "sk", "slovenian": "sl",
}

NOISE = re.compile(r"\*[^*]*\*|\[[^\]]*\]|\([^)]*\)|[♪♫¶]")
JUNK = {"", "music", "music.", "you", "thank you.", "thanks for watching!", "bye.", "."}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def clean(text):
    text = " ".join(NOISE.sub(" ", text).split())
    if not re.search(r"[^\W\d_]{2}", text) or text.lower() in JUNK:
        return ""
    return text


# ---------------------------------------------------------------- speech engines


def wav_bytes(samples):
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm)
    return buf.getvalue()


_whisper_lock = threading.Lock()  # whisper-server decodes one request at a time anyway


def whisper(samples, prompt="", language="auto", detect_only=False):
    """Transcribe with the local whisper-server. Returns (text, language code).

    detect_only skips decoding and only identifies the spoken language.
    """
    boundary = uuid.uuid4().hex
    parts = []
    fields = [("response_format", "verbose_json"), ("temperature", "0"), ("prompt", prompt), ("language", language)]
    if detect_only:
        fields.append(("detect_language", "true"))
    for k, v in fields:
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n'
        f"Content-Type: audio/wav\r\n\r\n".encode() + wav_bytes(samples) + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())
    req = urllib.request.Request(
        WHISPER, data=b"".join(parts), headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )
    with _whisper_lock, urllib.request.urlopen(req, timeout=30) as r:
        d = json.load(r)
    lang = d.get("language") or language
    return clean(d.get("text", "")), LANG_NAMES.get(lang, lang)


def load_parakeet():
    if not os.path.exists(os.path.join(PARAKEET, "encoder.int8.onnx")):
        log(f"Parakeet not found in {PARAKEET}; using whisper for every language (slower). Run setup.sh.")
        return None
    import sherpa_onnx

    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=os.path.join(PARAKEET, "encoder.int8.onnx"),
        decoder=os.path.join(PARAKEET, "decoder.int8.onnx"),
        joiner=os.path.join(PARAKEET, "joiner.int8.onnx"),
        tokens=os.path.join(PARAKEET, "tokens.txt"),
        model_type="nemo_transducer",
        num_threads=THREADS,
    )

    def parakeet(samples):
        """Returns [[word, start seconds], ...]."""
        s = rec.create_stream()
        s.accept_waveform(SR, samples)
        rec.decode_stream(s)
        words = []
        for tok, ts in zip(s.result.tokens, s.result.timestamps):
            if tok.startswith(" ") or not words:
                words.append([tok.strip(), ts])
            else:
                words[-1][0] += tok
        return [w for w in words if w[0]]

    return parakeet


def load_vad():
    import sherpa_onnx

    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = SILERO
    cfg.silero_vad.threshold = 0.5
    cfg.silero_vad.min_silence_duration = MIN_SILENCE_S
    cfg.silero_vad.min_speech_duration = 0.2
    cfg.silero_vad.max_speech_duration = MAX_UTT_S
    cfg.sample_rate = SR
    cfg.num_threads = 1
    return sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=60)


# ---------------------------------------------------------------- translation


def load_translator():
    import ctranslate2
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
    tr = ctranslate2.Translator(NLLB_DIR, device="cpu", compute_type="int8", inter_threads=1, intra_threads=THREADS)
    cache = {}

    def translate(text, tgt=DEFAULT_LANG, src_lang="eng_Latn"):
        key = (text, tgt, src_lang)
        if key in cache:
            return cache[key]
        # NLLB tends to drop later sentences of a multi-sentence input, so translate each one.
        tok.src_lang = src_lang
        parts = [p for p in re.split(r"(?<=[.!?。！？])\s+", text) if p.strip()] or [text]
        batch = [tok.convert_ids_to_tokens(tok.encode(p)) for p in parts]
        # Greedy: beam 2 bought nothing visible on captions and costs latency on every draft.
        res = tr.translate_batch(batch, target_prefix=[[tgt]] * len(batch), beam_size=1, max_decoding_length=200)
        out = " ".join(tok.decode(tok.convert_tokens_to_ids(r.hypotheses[0][1:]), skip_special_tokens=True) for r in res)
        if len(cache) > 512:
            cache.clear()
        cache[key] = out
        return out

    return translate


# ---------------------------------------------------------------- captions


class Utterance:
    def __init__(self, uid, start, lang, engine):
        self.uid = uid
        self.start = start  # absolute sample index where speech began (padded)
        self.lang = lang  # whisper code once known
        self.engine = engine  # "parakeet" or "whisper"
        self.lang_ready = threading.Event()
        self.lid_started = False
        self.text = ""
        self.decoded_to = start  # absolute sample index covered by the last decode
        self.committed = []  # words locked in (agreed by two decodes, not in the last second)
        self.commit_idx = start  # absolute sample index where the unlocked audio starts
        self.prev = []  # unlocked words of the previous draft
        self.first_shown = None  # wall time the first words of this utterance were on screen
        self.first_translated = None  # wall time the first translated words were on screen
        self.final_audio = None
        self.final_engine = None


class Feed:
    """Writes caption records; never lets a late draft overwrite a final."""

    def __init__(self, path):
        open(path, "a").close()
        self.f = open(path, "a", buffering=1)
        self.lock = threading.Lock()
        self.finals = set()
        self.translation = {}

    def write(self, utt, original, translation, final):
        with self.lock:
            if utt.uid in self.finals:
                return
            if translation is None:
                translation = self.translation.get(utt.uid)
            else:
                self.translation[utt.uid] = translation
            if final:
                self.finals.add(utt.uid)
                self.translation.pop(utt.uid, None)
            rec = {"id": utt.uid, "original": original, "translation": translation, "final": final}
            self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            now = time.time()
            if utt.first_shown is None:
                utt.first_shown = now
            if translation and utt.first_translated is None:
                utt.first_translated = now


class Translator(threading.Thread):
    """Translation off the speech thread. Finals are never dropped; drafts keep only the newest."""

    def __init__(self, translate, feed, on_final):
        super().__init__(daemon=True)
        self.translate, self.feed, self.on_final = translate, feed, on_final
        self.cv = threading.Condition()
        self.finals = deque()
        self.draft = None

    def submit(self, utt, text, final):
        with self.cv:
            if final:
                self.finals.append((utt, text))
                if self.draft and self.draft[0] is utt:
                    self.draft = None
            else:
                self.draft = (utt, text)
            self.cv.notify()

    def run(self):
        while True:
            with self.cv:
                while not self.finals and not self.draft:
                    self.cv.wait()
                if self.finals:
                    (utt, text), final = self.finals.popleft(), True
                else:
                    (utt, text), final = self.draft, False
                    self.draft = None
            if final:
                utt.lang_ready.wait(timeout=3)  # spoken-language check is usually done by now
                if utt.engine == "whisper" and utt.final_engine == "parakeet":
                    # The check found a language Parakeet does not speak: redo this one with whisper.
                    try:
                        text = whisper(utt.final_audio, "", utt.lang)[0] or text
                    except Exception as e:
                        log("whisper redo failed:", e)
            tgt = target()
            src = NLLB.get(utt.lang) if utt.lang else None
            if src == tgt:
                out = text  # already in the target language: show it as the caption
                original = ""
            elif src is None:
                out = None if not final else text  # language unknown yet: original only
                original = text if not final else ""
            else:
                try:
                    out = self.translate(text, tgt, src)
                except Exception as e:  # keep captions flowing
                    log("translate failed:", e)
                    out = text
                original = text
            if not final and original:
                original = utt.text or original  # the source line shows the newest draft
            self.feed.write(utt, original, out, final)
            if final:
                self.on_final(utt, text, out)


class Audio:
    """Audio from ears-stream, with the wall-clock time each sample arrived."""

    def __init__(self, cmd):
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        self.lock = threading.Lock()
        self.cv = threading.Condition(self.lock)
        self.pending = []
        self.ended = False
        self.total = 0  # samples received
        self.marks = deque()  # (absolute sample index, wall time) at each read
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        n = SR // 50 * 4  # 20 ms reads
        while True:
            data = self.proc.stdout.read1(n) if hasattr(self.proc.stdout, "read1") else self.proc.stdout.read(n)
            if not data:
                with self.cv:
                    self.ended = True
                    self.cv.notify()
                return
            with self.cv:
                self.pending.append(data)
                self.cv.notify()

    def take(self, timeout):
        """All audio received since the last call (blocks up to timeout for some)."""
        with self.cv:
            if not self.pending and not self.ended:
                self.cv.wait(timeout)
            data, self.pending = b"".join(self.pending), []
            ended = self.ended
        usable = len(data) // 4 * 4
        if usable != len(data):  # keep partial samples for the next call
            with self.cv:
                self.pending.insert(0, data[usable:])
            data = data[:usable]
        samples = np.frombuffer(data, dtype="<f4")
        if len(samples):
            self.total += len(samples)
            self.marks.append((self.total, time.time()))
            while len(self.marks) > 3000:
                self.marks.popleft()
        return samples, ended and not len(samples)

    def wall_at(self, index):
        """Wall time at which sample `index` had arrived."""
        marks = self.marks
        if not marks:
            return time.time()
        i = bisect_left([m[0] for m in marks], index)
        return marks[min(i, len(marks) - 1)][1]


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))] if xs else float("nan")


def main():
    translate = load_translator()
    log("translator ready:", translate("Hello, how are you?"))
    parakeet = load_parakeet()
    vad = load_vad()
    feed = Feed(FEED)

    first_lat, tr_lat, final_lat = [], [], []
    sticky = {"lang": None}  # last spoken language heard, for routing the next utterance

    def on_final(utt, text, out):
        end = utt.end_index
        fl = time.time() - audio.wall_at(end)
        onset = audio.wall_at(utt.speech_start)
        dl = (utt.first_shown or time.time()) - onset
        tl = (utt.first_translated or time.time()) - onset
        first_lat.append(dl)
        tr_lat.append(tl)
        final_lat.append(fl)
        log(
            f"[{utt.lang}->{target()} {utt.engine}: words on screen {dl * 1000:.0f} ms after speech start, "
            f"translated {tl * 1000:.0f} ms, final {fl * 1000:.0f} ms after speech end] {text}  ->  {out}"
        )

    mt = Translator(translate, feed, on_final)
    mt.start()

    cmd = shlex.split(os.environ["SUBTEXT_EARS_CMD"]) if os.environ.get("SUBTEXT_EARS_CMD") else [STREAM]
    audio = Audio(cmd + sys.argv[1:])

    # Rolling buffer of recent audio, indexed by absolute sample number.
    buf = np.zeros(0, dtype=np.float32)
    buf_start = 0

    def clip(a, b):
        a, b = max(a, buf_start), min(b, buf_start + len(buf))
        return buf[a - buf_start : b - buf_start]

    uid = 0
    utt = None
    prompt = ""
    lid_jobs = deque()
    lid_cv = threading.Condition()
    last_peak_log = 0.0
    loud = False

    def lid_worker():
        while True:
            with lid_cv:
                while not lid_jobs:
                    lid_cv.wait()
                u, samples = lid_jobs.popleft()
            try:
                _, lang = whisper(samples, "", "auto", detect_only=True)
            except Exception as e:
                log("language check failed (is whisper-server up?):", e)
                lang = u.lang or sticky["lang"] or "en"
            u.lang = lang
            sticky["lang"] = lang
            if lang not in PARAKEET_LANGS:
                u.engine = "whisper"
            u.lang_ready.set()

    threading.Thread(target=lid_worker, daemon=True).start()

    def start_utt(start):
        nonlocal uid
        uid += 1
        src = source()
        if src != "auto":
            lang = src
        else:
            lang = sticky["lang"]
        engine = "parakeet" if parakeet and (lang is None or lang in PARAKEET_LANGS) else "whisper"
        u = Utterance(uid, start, lang if src != "auto" else None, engine)
        u.speech_start = start
        u.guess = lang  # routing guess until the language check says otherwise
        if src != "auto":
            u.lang_ready.set()
        return u

    def decode_parakeet(u, end, final):
        """Decode only the audio after the locked words (LocalAgreement-2), so drafts stay cheap
        however long the utterance gets."""
        # Decode with a little already-locked audio in front, so the first new word is not cut,
        # then drop the words that belong to that context.
        ctx = min(int(CTX_S * SR), u.commit_idx - max(u.start, buf_start)) if u.committed else 0
        win = clip(u.commit_idx - ctx, end)
        words = [[w, t - ctx / SR] for w, t in parakeet(win)]
        words = [w for w in words if w[1] >= -0.08] if ctx else words
        # The window can start inside the last locked word; drop a repeat of it.
        norm = lambda w: re.sub(r"[^\w']", "", w.lower())
        for k in (3, 2, 1):
            if len(words) >= k and len(u.committed) >= k and \
                    [norm(w) for w, _ in words[:k]] == [norm(w) for w in u.committed[-k:]]:
                words = words[k:]
                break
        cur = [w for w, _ in words]
        if not final and len(win) - ctx > COMMIT_AFTER_S * SR:
            n = 0
            while n < min(len(cur), len(u.prev)) and cur[n] == u.prev[n]:
                n += 1
            limit = (len(win) - ctx) / SR - HOLD_BACK_S
            while n > 0 and words[n - 1][1] > limit:
                n -= 1
            if 0 < n < len(words):
                u.committed += cur[:n]
                u.commit_idx += max(0, int(words[n][1] * SR))
                cur = cur[n:]
        if len(cur) < len(u.prev) - 2:
            # Parakeet sometimes returns nothing for a window that starts mid-sentence. Never let a
            # caption go backwards: keep the last draft, and for the final decode the whole utterance.
            if not final:
                return u.text
            return clean(" ".join(w for w, _ in parakeet(clip(u.start, end))))
        u.prev = cur
        return clean(" ".join(u.committed + cur))

    def decode(u, end, final):
        nonlocal prompt
        if u.engine == "parakeet":
            text = decode_parakeet(u, end, final)
        else:
            samples = clip(u.start, end)
            same = u.lang is not None and u.lang == prompt_lang[0]
            text, lang = whisper(samples, prompt if final and same else "", u.lang or "auto")
            if source() == "auto":
                u.lang = lang
                sticky["lang"] = lang
                u.lang_ready.set()
                if parakeet and lang in PARAKEET_LANGS:
                    u.engine = "parakeet"
        if final and text:
            prompt, prompt_lang[0] = text[-200:], u.lang
        return text

    def maybe_lid(u, final):
        """Auto mode on Parakeet: ask whisper which language this is, in the background."""
        if u.lid_started or u.engine != "parakeet" or source() != "auto":
            return
        if not final and (buf_start + len(buf) - u.start) < LID_AT_S * SR:
            return
        u.lid_started = True
        samples = clip(u.start, u.start + int(3 * SR))
        with lid_cv:
            lid_jobs.append((u, samples.copy()))
            lid_cv.notify()

    def emit_draft(u, text):
        if not text or text == u.text:
            return
        u.text = text
        feed.write(u, text, None, False)  # source words now, translation catches up
        mt.submit(u, text, False)

    prompt_lang = [None]  # language of the whisper prompt; never prompt across languages
    last_end = [0]  # absolute sample index where the last caption's audio ended
    draft_cost = [0.0]  # smoothed seconds per draft decode
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())

    try:
        while not stop.is_set():
            samples, ended = audio.take(0.05)
            if ended:
                log("capture ended")
                break
            if not len(samples):
                continue
            buf = np.concatenate([buf, samples])
            if len(buf) > 40 * SR:
                cut = len(buf) - 30 * SR
                buf, buf_start = buf[cut:], buf_start + cut
            now_idx = buf_start + len(buf)

            peak = float(np.abs(samples).max())
            loud = loud or peak > 0.01
            if not loud and time.time() - last_peak_log > 15:
                last_peak_log = time.time()
                log("silent audio. If it never changes, grant System Audio Recording to Terminal.")

            vad.accept_waveform(samples)

            # Finished segments: decode the whole thing once and commit it.
            while not vad.empty():
                seg = vad.front
                seg_start, seg_len = seg.start, len(seg.samples)
                seg_end = seg_start + seg_len
                vad.pop()
                if utt is not None and vad.is_speech_detected() and seg_end - utt.start < 2 * MAX_UTT_S * SR:
                    # Speech already resumed after a short pause: keep this caption growing.
                    continue
                u = utt or start_utt(seg_start - int(PAD_S * SR))
                if utt is None:
                    u.speech_start = seg_start
                u.end_index = seg_end
                audio_seg = clip(seg_start - int(PAD_S * SR), seg_start + seg_len + int(PAD_S * SR))
                maybe_lid(u, final=True)
                if u.engine == "parakeet" and source() == "auto" and u.lang is None:
                    u.lang = u.guess  # replaced by the language check if it disagrees
                u.final_audio, u.final_engine = audio_seg.copy(), u.engine
                if u.engine == "parakeet" and u.text and u.decoded_to >= seg_end + int(0.25 * SR):
                    # The last draft already heard all of it: commit without decoding again. It may
                    # have heard a little past the pause too, so the next caption starts after it.
                    text, covered = u.text, u.decoded_to
                else:
                    text = decode(u, seg_end + int(PAD_S * SR), final=True)
                    covered = max(seg_end, u.commit_idx)
                utt = None
                last_end[0] = covered
                if vad.is_speech_detected():
                    # Forced split of a long run of speech: the next caption starts where this one ends.
                    utt = start_utt(covered)
                if not text:
                    if u.text:
                        feed.write(u, "", "", True)  # drafts turned out to be noise: clear them
                    continue
                u.text = text
                feed.write(u, text, None, False)
                mt.submit(u, text, True)

            # Speech in progress: draft it every DECODE_MS of new audio.
            if vad.is_speech_detected():
                if utt is None:
                    # Silero needs min_speech_duration to fire; start a little before that, but never
                    # leave a gap after a caption that was just cut (long speech is split without a pause).
                    start = max(buf_start, now_idx - int((0.2 + 0.1 + PAD_S) * SR))
                    if 0 <= start - last_end[0] < int(0.5 * SR):
                        start = last_end[0]
                    utt = start_utt(start)
                maybe_lid(utt, final=False)
                # Back off when decoding is slow so drafts never starve the final or translation:
                # spend at most about half the wall clock on drafts.
                # Never back off before the first words of a caption are on screen.
                every = DECODE_MS / 1000 if not utt.text else max(DECODE_MS / 1000, 2 * draft_cost[0])
                if now_idx - utt.decoded_to >= every * SR:
                    utt.decoded_to = now_idx
                    if utt.engine == "parakeet" and utt.lang is None and source() == "auto":
                        utt.lang = utt.guess
                    t = time.time()
                    try:
                        emit_draft(utt, decode(utt, now_idx, final=False))
                    except Exception as e:
                        log("draft decode failed:", e)
                    draft_cost[0] = 0.7 * draft_cost[0] + 0.3 * (time.time() - t)
    except KeyboardInterrupt:
        pass
    finally:
        time.sleep(0.5)  # let the last translation land
        if first_lat:
            log(
                f"latency over {len(first_lat)} utterances (p50 / p95): "
                f"first words {pct(first_lat, 50) * 1000:.0f} ms / {pct(first_lat, 95) * 1000:.0f} ms, "
                f"first translation {pct(tr_lat, 50) * 1000:.0f} ms / {pct(tr_lat, 95) * 1000:.0f} ms, "
                f"final after speech end {pct(final_lat, 50) * 1000:.0f} ms / {pct(final_lat, 95) * 1000:.0f} ms"
            )
        audio.proc.terminate()


if __name__ == "__main__":
    main()

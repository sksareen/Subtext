"""Stand-in for ears-stream: plays a 16 kHz mono WAV to stdout as f32le at real-time speed.

Measure caption latency without capture permission or speakers:
    SUBTEXT_EARS_CMD="python replay.py talk.wav" uv run python live.py
"""

import sys
import time
import wave

import numpy as np

with wave.open(sys.argv[1]) as w:
    assert w.getframerate() == 16000 and w.getnchannels() == 1, "need 16 kHz mono (ffmpeg -ar 16000 -ac 1)"
    x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype("<f4") / 32768
x = np.concatenate([x, np.zeros(16000 * 2, dtype="<f4")])  # trailing silence ends the last utterance
step, t0 = 320, time.time()  # 20 ms frames, like Core Audio
for i in range(0, len(x), step):
    time.sleep(max(0.0, t0 + i / 16000 - time.time()))
    sys.stdout.buffer.write(x[i : i + step].tobytes())
    sys.stdout.buffer.flush()

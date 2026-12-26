"""Word timestamps with faster-whisper (Windows, Linux, Intel Macs), for tools/words.mjs.

    uv run --no-project --with faster-whisper python tools/py/fw_words.py <audio> <out.json> [--model large-v3-turbo]

Writes [{"word": "Meet", "start": 0.30, "end": 0.56}, ...] (seconds). Runs on the CPU (int8) unless CUDA is available.
The model (~1.6 GB) downloads on first use into the Hugging Face cache.
"""
import argparse
import json

from faster_whisper import WhisperModel

ap = argparse.ArgumentParser()
ap.add_argument("audio")
ap.add_argument("out")
ap.add_argument("--model", default="large-v3-turbo")
a = ap.parse_args()

model = WhisperModel(a.model, device="cpu", compute_type="int8")
segments, _info = model.transcribe(a.audio, language="en", word_timestamps=True, vad_filter=False)
words = [{"word": w.word.strip(), "start": round(w.start, 3), "end": round(w.end, 3)} for s in segments for w in (s.words or [])]
with open(a.out, "w", encoding="utf-8") as f:
    json.dump(words, f)
print(f"{len(words)} words")

"""WhoDat: a RunPod Serverless worker that turns a visit recording into
speaker-labelled lines.

Whisper writes down the words, pyannote tells the voices apart, and WhisperX
matches each word to its speaker. The worker keeps no copies: audio is written
to a temporary folder for the length of one job and deleted at the end, and
nothing it hears is logged.

Input (the "input" object of a RunPod job):
  audio_urls    list of links to the pieces of one recording, in order.
                Pieces from the phone's MediaRecorder are not playable on their
                own (only the first carries the file header), so they are joined
                byte for byte before decoding.
  audio_b64     instead of audio_urls: one whole file, base64 (testing only).
  profile       "general" (Whisper as it comes) or "medical" (adds the hints).
  hints         up to about 200 words the speakers are likely to say; most
                important first (the patient's own medicines). Medical only.
  language      default "en".
  min_speakers, max_speakers   optional limits for the voice separation.
  warmup        true: load the models and return, so the first real job is fast.

Output:
  {"segments": [{"speaker": "SPEAKER_00", "start": 0.4, "end": 3.1, "text": "..."}],
   "duration": seconds of audio, "timings": {...}, "model": "...", "profile": "..."}
"""

import base64
import dataclasses
import os
import shutil
import subprocess
import tempfile
import time
import urllib.request

import runpod
import torch
import whisperx

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COMPUTE_TYPE = os.environ.get("COMPUTE_TYPE", "float16" if DEVICE == "cuda" else "int8")
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "large-v3")
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "16"))
HF_TOKEN = os.environ.get("HF_TOKEN")
MAX_PROMPT_CHARS = 800  # Whisper's prompt holds about 224 tokens.
MAX_DOWNLOAD_BYTES = 400 * 1024 * 1024
MAX_PIECES = 400

_models = {}


def load_models(language):
  if "asr" not in _models:
    _models["asr"] = whisperx.load_model(
      WHISPER_MODEL, DEVICE, compute_type=COMPUTE_TYPE, language=language)
  if ("align", language) not in _models:
    _models[("align", language)] = whisperx.load_align_model(
      language_code=language, device=DEVICE)
  if "diarize" not in _models:
    if not HF_TOKEN:
      raise RuntimeError("HF_TOKEN is not set: the voice-separation model needs it.")
    try:
      from whisperx.diarize import DiarizationPipeline
    except ImportError:
      DiarizationPipeline = whisperx.DiarizationPipeline
    _models["diarize"] = DiarizationPipeline(use_auth_token=HF_TOKEN, device=DEVICE)
  return _models["asr"], _models[("align", language)], _models["diarize"]


def build_prompt(hints):
  """Turn the hint words into a short prompt Whisper reads as context."""
  words = []
  seen = set()
  for raw in hints or []:
    word = " ".join(str(raw).split())[:60]
    key = word.lower()
    if word and key not in seen:
      seen.add(key)
      words.append(word)
  prompt = ""
  for word in words:
    nxt = (prompt + ", " + word) if prompt else word
    if len(nxt) + 1 > MAX_PROMPT_CHARS:
      break
    prompt = nxt
  return (prompt + ".") if prompt else None


def set_prompt(asr, prompt):
  """Change the prompt on the loaded model without reloading it."""
  opts = asr.options
  if dataclasses.is_dataclass(opts):
    asr.options = dataclasses.replace(opts, initial_prompt=prompt, hotwords=prompt)
  else:
    fields = {"initial_prompt": prompt}
    if "hotwords" in getattr(opts, "_fields", ()):
      fields["hotwords"] = prompt
    asr.options = opts._replace(**fields)


def fetch_audio(job_input, folder):
  joined = os.path.join(folder, "joined.bin")
  total = 0
  with open(joined, "wb") as out:
    if job_input.get("audio_b64"):
      data = base64.b64decode(job_input["audio_b64"])
      total = len(data)
      out.write(data)
    else:
      urls = job_input.get("audio_urls") or []
      if not urls or len(urls) > MAX_PIECES:
        raise ValueError("audio_urls must hold 1 to %d links." % MAX_PIECES)
      for url in urls:
        if not str(url).startswith("https://"):
          raise ValueError("Audio links must be https.")
        with urllib.request.urlopen(url, timeout=60) as resp:
          while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
              break
            total += len(chunk)
            if total > MAX_DOWNLOAD_BYTES:
              raise ValueError("The recording is too large.")
            out.write(chunk)
  if total == 0:
    raise ValueError("No audio received.")
  wav = os.path.join(folder, "audio.wav")
  subprocess.run(
    ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", joined,
     "-ac", "1", "-ar", "16000", wav],
    check=True)
  return wav


def handler(job):
  job_input = job.get("input") or {}
  language = job_input.get("language") or "en"
  t0 = time.time()
  asr, align, diarize = load_models(language)
  timings = {"load": round(time.time() - t0, 2)}
  if job_input.get("warmup"):
    return {"warm": True, "timings": timings, "model": WHISPER_MODEL}

  profile = job_input.get("profile") or "general"
  if profile not in ("general", "medical"):
    return {"error": "profile must be general or medical."}
  prompt = build_prompt(job_input.get("hints")) if profile == "medical" else None

  folder = tempfile.mkdtemp(prefix="whodat-")
  try:
    t = time.time()
    wav = fetch_audio(job_input, folder)
    audio = whisperx.load_audio(wav)
    timings["fetch"] = round(time.time() - t, 2)

    t = time.time()
    set_prompt(asr, prompt)
    result = asr.transcribe(audio, batch_size=BATCH_SIZE, language=language)
    timings["words"] = round(time.time() - t, 2)

    t = time.time()
    align_model, metadata = align
    result = whisperx.align(result["segments"], align_model, metadata, audio, DEVICE,
                            return_char_alignments=False)
    timings["align"] = round(time.time() - t, 2)

    t = time.time()
    limits = {k: int(job_input[k]) for k in ("min_speakers", "max_speakers")
              if job_input.get(k)}
    turns = diarize(audio, **limits)
    result = whisperx.assign_word_speakers(turns, result)
    timings["speakers"] = round(time.time() - t, 2)
  finally:
    shutil.rmtree(folder, ignore_errors=True)

  segments = []
  for seg in result.get("segments", []):
    text = (seg.get("text") or "").strip()
    if not text:
      continue
    segments.append({
      "speaker": seg.get("speaker") or "UNKNOWN",
      "start": round(float(seg.get("start", 0)), 2),
      "end": round(float(seg.get("end", 0)), 2),
      "text": text,
    })
  timings["total"] = round(time.time() - t0, 2)
  return {
    "segments": segments,
    "duration": round(len(audio) / 16000, 1),
    "timings": timings,
    "model": WHISPER_MODEL,
    "profile": profile,
  }


if __name__ == "__main__":
  runpod.serverless.start({"handler": handler})

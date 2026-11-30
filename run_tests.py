"""Send each practice recording to the WhoDat, both versions, and score it.

Standard library only. The RunPod key is read from the environment and never
written anywhere:
  $env:RUNPOD_API_KEY = "..."; $env:RUNPOD_LISTEN_ENDPOINT = "<endpoint id>"
  py run_tests.py --audio docs/private/product/test-audio \
     --scripts docs/private/product/design/scribe-practice-visits.md

Recordings are named like A-1m-quiet.m4a: the letter picks the script. Free-talk
recordings (no script letter) are transcribed but not scored. Results go to
<audio>/results/. Use made-up recordings only.
"""

import argparse
import base64
import json
import os
import sys
import time
import urllib.request

from score import parse_scripts, score

AUDIO_EXT = (".m4a", ".mp3", ".wav", ".webm", ".ogg", ".mp4", ".aac", ".flac")
MAX_B64_BYTES = 14 * 1024 * 1024  # RunPod's request limit is 20 MB after base64.


def call(endpoint, key, payload, timeout=900):
  base = "https://api.runpod.ai/v2/%s" % endpoint
  headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
  req = urllib.request.Request(base + "/run", json.dumps({"input": payload}).encode(), headers)
  with urllib.request.urlopen(req, timeout=60) as resp:
    job = json.load(resp)
  deadline = time.time() + timeout
  while time.time() < deadline:
    time.sleep(3)
    req = urllib.request.Request(base + "/status/" + job["id"], headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
      status = json.load(resp)
    if status.get("status") in ("COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"):
      return status
  raise TimeoutError("Job %s did not finish." % job["id"])


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--audio", required=True)
  ap.add_argument("--scripts", required=True)
  ap.add_argument("--profiles", default="general,medical")
  args = ap.parse_args()
  key = os.environ.get("RUNPOD_API_KEY")
  endpoint = os.environ.get("RUNPOD_LISTEN_ENDPOINT")
  if not key or not endpoint:
    sys.exit("Set RUNPOD_API_KEY and RUNPOD_LISTEN_ENDPOINT first.")
  with open(args.scripts, encoding="utf-8") as f:
    scripts, terms = parse_scripts(f.read())
  out_dir = os.path.join(args.audio, "results")
  os.makedirs(out_dir, exist_ok=True)

  print("Waking the engine...")
  print(json.dumps(call(endpoint, key, {"warmup": True}).get("output")))

  rows = []
  for name in sorted(os.listdir(args.audio)):
    if not name.lower().endswith(AUDIO_EXT):
      continue
    path = os.path.join(args.audio, name)
    if os.path.getsize(path) > MAX_B64_BYTES:
      print("Skipping %s: too large to send directly (split it or host it)." % name)
      continue
    with open(path, "rb") as f:
      b64 = base64.b64encode(f.read()).decode()
    letter = name[0].upper() if name[:2].upper()[1:] == "-" else None
    for profile in args.profiles.split(","):
      started = time.time()
      status = call(endpoint, key, {"audio_b64": b64, "profile": profile,
                                    "hints": terms, "language": "en"})
      wall = round(time.time() - started, 1)
      stem = "%s.%s" % (os.path.splitext(name)[0], profile)
      with open(os.path.join(out_dir, stem + ".json"), "w", encoding="utf-8") as f:
        json.dump(status, f, indent=2)
      if status.get("status") != "COMPLETED":
        print("%s %s: %s" % (name, profile, status.get("status")))
        continue
      output = status["output"]
      row = {"file": name, "profile": profile, "wall_seconds": wall,
             "audio_seconds": output.get("duration"), "timings": output.get("timings")}
      if letter in scripts:
        row.update(score(scripts[letter], output.get("segments", []), terms))
      rows.append(row)
      print(json.dumps({k: row.get(k) for k in (
        "file", "profile", "words", "words_no_numbers", "medicines", "speakers",
        "voices_found", "wall_seconds")}))

  with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
    json.dump(rows, f, indent=2)
  print("Saved %d results to %s" % (len(rows), out_dir))


if __name__ == "__main__":
  main()

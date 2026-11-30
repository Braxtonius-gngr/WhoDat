# WhoDat

Who said what. WhoDat turns a recording of a conversation into lines labelled by speaker. Whisper writes down the words, pyannote tells the voices apart, and WhisperX matches each word to its speaker. It runs as a RunPod Serverless worker, which is billed only while it works.

It is built to be reused: nothing in it is specific to one app. It holds no keys and keeps no copies of what it hears.

## Two versions, one setup
- `general`: Whisper as it comes.
- `medical` (**WhoDatMD**): the same model, given a list of words the speakers are likely to say (`hints`), most important first. A small trained add-on may follow if the tests show the hints are not enough.

Each request picks one. See the top of [handler.py](handler.py) for the input and output.

## Files
| File | What it is |
|---|---|
| `handler.py` | The worker |
| `Dockerfile`, `requirements.txt` | The image RunPod runs |
| `score.py` | Scores a result against the script that was read aloud: words, medicine names, speakers |
| `run_tests.py` | Sends each practice recording to the engine in both versions and scores it |
| `test_score.py` | Tests for the scorer (`py -m unittest`) |

## Setting it up
1. Hugging Face: accept the terms of `pyannote/speaker-diarization-3.1` and `pyannote/segmentation-3.0`, and make a read token.
2. RunPod: build this repository's image, or point a Serverless endpoint at this repository. A 24 GB card is enough. Set `HF_TOKEN` in the endpoint's secrets. Idle timeout: 300 seconds. Max workers: 1.
3. Make a RunPod API key. The calling app keeps it on its server, never in a browser.

## Licences
WhisperX: BSD-2-Clause. faster-whisper: MIT. Whisper weights: MIT. pyannote.audio and its diarization models: MIT, behind a Hugging Face terms page that the account owner accepts.

## Privacy
Audio exists on the worker only for the length of one job, in a temporary folder that is deleted at the end. Text is returned, not logged. Never use real patient recordings for testing or training.

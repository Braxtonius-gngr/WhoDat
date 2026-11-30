# WhoDat worker for RunPod Serverless (GPU).
# Build:  docker build -t whodat .
# Secrets are set on the RunPod endpoint, never baked in: HF_TOKEN.
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

RUN apt-get update \
  && apt-get install -y --no-install-recommends ffmpeg \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake the Whisper and alignment weights into the image so a cold start does
# not download them. The voice-separation model is gated and is fetched at
# first start with HF_TOKEN.
ARG WHISPER_MODEL=large-v3
ENV WHISPER_MODEL=${WHISPER_MODEL}
RUN python -c "import whisperx; whisperx.load_model('${WHISPER_MODEL}', 'cpu', compute_type='int8', language='en'); whisperx.load_align_model(language_code='en', device='cpu')"

COPY handler.py .
CMD ["python", "-u", "handler.py"]

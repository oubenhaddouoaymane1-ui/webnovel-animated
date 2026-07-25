# Arabic Narrative Video Service

A production-oriented FastAPI microservice that turns Arabic narrative text and a source image into a narrated MP4 with RTL ASS subtitles. It is designed for small deployments: work is processed asynchronously, only one render runs by default, and media is streamed through FFmpeg instead of being loaded into Python memory.

## Features

- FastAPI endpoints compatible with n8n webhooks.
- `X-API-KEY` authentication on every render, status, and download endpoint.
- `ar-EG-SalmaNeural` Edge TTS narration with gentle pauses and a slower speaking rate.
- Optional looping background music mixed at `-35dB`.
- Ken Burns zoom movement, H.264/AAC MP4 output, and Arabic ASS subtitles aligned from the right.
- Dynamic video bitrate calculated from duration, audio bitrate, and a 1 MB overhead margin. The service rejects output at or above `TARGET_MAX_BYTES` (47 MiB by default), staying below Telegram's 48 MB limit.
- FFmpeg process groups are terminated on render timeout, preventing orphaned encoder processes.
- Input streams and stale temporary directories are bounded and cleaned up.
- An eighteen-stage local rendering pipeline provides Arabic cleansing and Edge TTS,
  DDGS canon lookup, persistent character memory, sentence storyboards, mood and
  monochrome manga style enforcement, SDXL with a local Stable Diffusion fallback,
  GFPGAN restoration, explicit CUDA cache release, Depth-Anything maps, OpenCV VFX,
  faster-whisper alignment, librosa visualization, RTL subtitles, ducked ambient
  audio, FFmpeg `xfade` transitions, bounded encoding, telemetry, and cleanup.
- Heavy model stages are disabled by default so CPU-only deployments do not download
  large weights. Enabling them never blocks export: source-image and proportional
  timing fallbacks remain available when a model, network lookup, or GPU is missing.

## Run locally

Prerequisites: Python 3.12+, FFmpeg, and an Arabic-capable font such as Noto Naskh Arabic.

```bash
cp .env.example .env
# Set API_KEY to a long random value.
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --loop uvloop
```

The service listens on `http://localhost:8000`. Interactive API documentation is available at `/docs`. The health check at `/healthz` is intentionally public for platform probes.

To enable optional heavyweight stages, set `ENABLE_WEB_SEARCH=true`,
`ENABLE_IMAGE_GENERATION=true`, `ENABLE_DEPTH_MAPPING=true`,
`ENABLE_FACE_RESTORATION=true`, `ENABLE_AUDIO_ALIGNMENT=true`,
`ENABLE_AUDIO_VISUALIZER=true`, or `ENABLE_VFX=true` in `.env`. Model weights are
downloaded by the selected open-source libraries on first use and require enough disk,
RAM, and usually a CUDA-capable GPU for practical render times.

## API usage

Submit a render:

```bash
curl -X POST http://localhost:8000/webhook/render \
  -H 'Content-Type: application/json' \
  -H 'X-API-KEY: replace-with-a-32-character-secret' \
  -d '{
    "narrative": "في صباح هادئ بدأت الحكاية من جديد.",
    "image_url": "https://example.com/image.jpg",
    "background_music_url": "https://example.com/music.mp3"
  }'
```

The `202` response contains a `job_id`. Poll `GET /jobs/{job_id}` with the same header. When `PUBLIC_BASE_URL` is configured, completed jobs include a `video_url`; otherwise the video can be streamed from `GET /jobs/{job_id}/video` while the process remains alive.

## Telegram

Set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` in `.env`. The bot sends Arabic progress messages and uploads the final MP4 automatically. The output cap is intentionally below the Telegram Bot API's upload limit.

## Docker

```bash
docker build -t arabic-video-service .
docker run --rm -p 8000:8000 --env-file .env arabic-video-service
```

For a 512 MB container, keep `MAX_CONCURRENT_JOBS=1`. Use object storage and a queue worker for durable multi-instance workloads; the included job registry is intentionally in-memory and suitable for a single free-tier instance.

## n8n workflow

Use an n8n HTTP Request node with `POST /webhook/render`, send the JSON payload above, and add the `X-API-KEY` header. Follow it with a polling HTTP Request node against `/jobs/{job_id}`. Telegram delivery is automatic when configured, so n8n does not need to carry the binary video through its own memory.

## Production notes

- Keep `.env` out of source control and rotate `API_KEY` regularly.
- Put the service behind HTTPS and a reverse proxy with request-rate limits.
- Set `PUBLIC_BASE_URL` only when the `/video` route is externally reachable and protected.
- The in-memory job store is not durable across restarts; use Redis/object storage when jobs must survive redeployments.

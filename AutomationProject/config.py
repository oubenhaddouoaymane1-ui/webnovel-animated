"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Arabic Narrative Video Service"
    environment: str = "production"
    api_key: str = Field(min_length=16)
    telegram_bot_token: str | None = None
    telegram_chat_id: str | None = None
    temp_dir: Path = Path("/tmp/arabic-video")
    max_concurrent_jobs: int = Field(default=1, ge=1, le=4)
    max_duration_seconds: int = Field(default=300, ge=1, le=1800)
    max_input_bytes: int = Field(default=15 * 1024 * 1024, ge=1_048_576)
    target_max_bytes: int = Field(default=47 * 1024 * 1024, ge=10 * 1024 * 1024)
    audio_bitrate_kbps: int = Field(default=96, ge=32, le=192)
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    tts_voice: str = "ar-SA-HamedNeural"
    public_base_url: str | None = None
    enable_web_search: bool = False
    enable_image_generation: bool = False
    enable_depth_mapping: bool = False
    enable_face_restoration: bool = False
    enable_audio_alignment: bool = False
    enable_audio_visualizer: bool = False
    enable_vfx: bool = False
    require_heavy_ml: bool = False
    whisper_model_size: str = "small"
    image_model_id: str = "stabilityai/stable-diffusion-xl-base-1.0"
    image_fallback_model_id: str = "runwayml/stable-diffusion-v1-5"
    image_steps: int = Field(default=20, ge=1, le=80)
    image_width: int = Field(default=1024, ge=256, le=1536)
    image_height: int = Field(default=1024, ge=256, le=1536)
    depth_model_id: str = "depth-anything/Depth-Anything-V2-Small-hf"
    face_model_path: str = "GFPGANv1.4.pth"
    character_memory_path: Path = Path("/tmp/arabic-video/character-memory.json")


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.temp_dir.mkdir(parents=True, exist_ok=True)
    return settings

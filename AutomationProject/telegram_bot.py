"""Small async Telegram Bot API client for progress and video delivery."""

from pathlib import Path

import httpx

from config import Settings


class TelegramBot:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @property
    def enabled(self) -> bool:
        return bool(self.settings.telegram_bot_token and self.settings.telegram_chat_id)

    @property
    def endpoint(self) -> str:
        return f"https://api.telegram.org/bot{self.settings.telegram_bot_token}"

    async def send_progress(self, message: str) -> None:
        if not self.enabled:
            return
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.post(
                f"{self.endpoint}/sendMessage",
                json={"chat_id": self.settings.telegram_chat_id, "text": message},
            )
            response.raise_for_status()

    async def send_video(self, video_path: Path, caption: str) -> None:
        if not self.enabled:
            return
        async with httpx.AsyncClient(timeout=120) as client:
            with video_path.open("rb") as video_file:
                response = await client.post(
                    f"{self.endpoint}/sendVideo",
                    data={"chat_id": self.settings.telegram_chat_id, "caption": caption},
                    files={"video": (video_path.name, video_file, "video/mp4")},
                )
            response.raise_for_status()

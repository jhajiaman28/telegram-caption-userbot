import os
from dataclasses import dataclass, field
from typing import List, Optional


def _parse_csv_list(raw: str) -> List[str]:
    return [
        item.strip().lstrip("@").lower()
        for item in (raw or "").split(",")
        if item.strip()
    ]


@dataclass
class UserbotConfig:
    api_id: int
    api_hash: str
    gemini_api_key: str
    session_string: Optional[str] = None
    session_name: str = "caption_userbot"
    trigger_keyword: str = "[final]"
    download_dir: str = "downloads"
    recipe_target_chats: List[str] = field(default_factory=list)
    allowed_caption_chats: List[str] = field(default_factory=list)
    allowed_users: List[str] = field(default_factory=list)
    max_media_mb: int = 200

    @classmethod
    def from_env(cls) -> "UserbotConfig":
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass

        api_id_raw = os.getenv("TELEGRAM_API_ID", "").strip()
        api_hash = os.getenv("TELEGRAM_API_HASH", "").strip()
        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        session_str = os.getenv("TELEGRAM_SESSION_STRING", "").strip() or None
        session_name = os.getenv("SESSION_NAME", "caption_userbot").strip() or "caption_userbot"
        trigger_keyword = os.getenv("TRIGGER_KEYWORD", "[final]").strip().lower() or "[final]"
        download_dir = os.getenv("DOWNLOAD_DIR", "downloads").strip() or "downloads"

        max_media_raw = os.getenv("MAX_MEDIA_MB", "200").strip()
        max_media_mb = int(max_media_raw) if max_media_raw.isdigit() else 200

        api_id = int(api_id_raw) if api_id_raw.isdigit() else 0

        return cls(
            api_id=api_id,
            api_hash=api_hash,
            gemini_api_key=gemini_key,
            session_string=session_str,
            session_name=session_name,
            trigger_keyword=trigger_keyword,
            download_dir=download_dir,
            recipe_target_chats=_parse_csv_list(os.getenv("RECIPE_TARGET_CHATS", "")),
            allowed_caption_chats=_parse_csv_list(os.getenv("ALLOWED_CAPTION_CHATS", "")),
            allowed_users=_parse_csv_list(os.getenv("ALLOWED_USERS", "")),
            max_media_mb=max_media_mb
        )

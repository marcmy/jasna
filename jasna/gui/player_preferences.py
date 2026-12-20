"""What the video player remembers between sessions, kept under "player" in settings.json:
volume, mute, the last folders used and where each recent video was left."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from jasna.user_settings import read_settings, update_settings

logger = logging.getLogger(__name__)

DEFAULT_VOLUME = 80
MAX_REMEMBERED_POSITIONS = 50
RESUME_MIN_SECONDS = 10.0
"""Positions this close to the start or the end are not worth resuming from."""


@dataclass
class PlayerPreferences:
    volume: int = DEFAULT_VOLUME
    muted: bool = False
    video_folder: str = ""
    screenshot_folder: str = ""
    positions: dict[str, float] = field(default_factory=dict)

    @classmethod
    def load(cls) -> "PlayerPreferences":
        data = read_settings().get("player")
        if not isinstance(data, dict):
            return cls()
        try:
            volume = max(0, min(100, int(data.get("volume", DEFAULT_VOLUME))))
        except (TypeError, ValueError):
            volume = DEFAULT_VOLUME
        positions = data.get("positions")
        return cls(
            volume=volume,
            muted=bool(data.get("muted", False)),
            video_folder=str(data.get("video_folder") or ""),
            screenshot_folder=str(data.get("screenshot_folder") or ""),
            positions={
                str(path): float(seconds)
                for path, seconds in (positions.items() if isinstance(positions, dict) else ())
                if isinstance(seconds, (int, float))
            },
        )

    def save(self) -> None:
        update_settings(
            player={
                "volume": int(self.volume),
                "muted": bool(self.muted),
                "video_folder": self.video_folder,
                "screenshot_folder": self.screenshot_folder,
                "positions": dict(self.positions),
            }
        )

    def resume_position(self, path: Path, duration: float) -> float | None:
        seconds = self.positions.get(_key(path))
        if seconds is None or not _worth_resuming(seconds, duration):
            return None
        return seconds

    def remember_position(self, path: Path, seconds: float, duration: float) -> None:
        """Keep where ``path`` was left, or forget it when it was played to (near) the end."""
        key = _key(path)
        self.positions.pop(key, None)
        if _worth_resuming(seconds, duration):
            self.positions[key] = round(float(seconds), 2)
            while len(self.positions) > MAX_REMEMBERED_POSITIONS:
                self.positions.pop(next(iter(self.positions)))


def _key(path: Path) -> str:
    try:
        return str(Path(path).resolve())
    except OSError:
        return str(path)


def _worth_resuming(seconds: float, duration: float) -> bool:
    return RESUME_MIN_SECONDS <= float(seconds) <= float(duration) - RESUME_MIN_SECONDS

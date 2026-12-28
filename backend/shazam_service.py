import asyncio
from pathlib import Path
from typing import Any
from shazamio import Shazam

from .config import SHAZAM_TIMEOUT_SEC


async def recognize_with_shazam(audio_path: str | Path) -> dict[str, Any] | None:
    """
    Identify a song clip using ShazamIO.
    Returns normalized metadata dict or None if no match is found.
    """
    shazam = Shazam()
    raw = await asyncio.wait_for(
        shazam.recognize(str(audio_path)),
        timeout=SHAZAM_TIMEOUT_SEC,
    )
    track = (raw or {}).get("track")
    if not track:
        return None

    images = track.get("images") or {}
    genres = track.get("genres") or {}
    sections = track.get("sections") or []
    album = ""
    year = ""
    for sec in sections:
        if sec.get("type") == "SONG":
            for meta in sec.get("metadata") or []:
                label = (meta.get("title") or "").lower()
                if label == "album" and not album:
                    album = meta.get("text") or ""
                elif label == "released" and not year:
                    year = meta.get("text") or ""

    return {
        "title": track.get("title") or "",
        "artist": track.get("subtitle") or "",
        "artwork_url": images.get("coverarthq") or images.get("coverart") or "",
        "genre": genres.get("primary") or "",
        "album": album,
        "year": year,
        "shazam_url": track.get("url") or "",
    }

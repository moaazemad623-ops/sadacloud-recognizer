from pathlib import Path
import re
from typing import Any
from urllib.parse import urlparse
import yt_dlp

ALLOWED_SC_HOSTS = (
    "soundcloud.com",
    "www.soundcloud.com",
    "m.soundcloud.com",
    "on.soundcloud.com",
    "snd.click",
)


def is_valid_soundcloud_url(url: str) -> bool:
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    return host in ALLOWED_SC_HOSTS or host.endswith(".soundcloud.com")


def _clean_artwork(info: dict[str, Any]) -> str:
    thumb = info.get("thumbnail") or ""
    if thumb:
        # Upgrade SoundCloud tiny square thumbnails to higher quality when possible
        return thumb.replace("-large.", "-t500x500.").replace("-t200x200.", "-t500x500.")
    thumbs = info.get("thumbnails") or []
    if thumbs:
        # Prefer largest thumbnail
        sorted_thumbs = sorted(
            thumbs,
            key=lambda t: (t.get("width") or 0) * (t.get("height") or 0),
            reverse=True,
        )
        url = sorted_thumbs[0].get("url") or ""
        return url.replace("-large.", "-t500x500.")
    return ""


def _tokenize(text: str) -> set[str]:
    cleaned = re.sub(r"[^\w\u0600-\u06FF]+", " ", (text or "").lower())
    return {tok for tok in cleaned.split() if len(tok) > 1}


def _score_candidate(title: str, artist: str, item: dict[str, Any]) -> float:
    target_tokens = _tokenize(f"{artist} {title}")
    title_tokens = _tokenize(title)
    cand_title_tokens = _tokenize(item.get("title") or "")
    cand_all_tokens = cand_title_tokens | _tokenize(item.get("artist") or "")

    if not target_tokens:
        return 0.0

    title_overlap = len(title_tokens & cand_title_tokens) / max(len(title_tokens), 1)
    overall_overlap = len(target_tokens & cand_all_tokens) / max(len(target_tokens), 1)

    # Slight penalty for covers/slowed/karaoke/remixes unless those words were in the target query
    strong_penalty_words = {"karaoke", "instrumental", "cover", "8d", "nightcore", "slowed", "reverb"}
    soft_penalty_words = {"remix", "mix", "mashup", "edit", "bootleg", "flip", "live", "حفلة", "ريمكس"}
    penalty = 0.0
    for w in strong_penalty_words:
        if w in cand_title_tokens and w not in title_tokens:
            penalty += 0.14
    for w in soft_penalty_words:
        if w in cand_title_tokens and w not in title_tokens:
            penalty += 0.07
    # Slight boost when candidate artist contains the target artist name
    artist_tokens = _tokenize(artist)
    if artist_tokens and artist_tokens.issubset(_tokenize(item.get("artist") or "")):
        penalty -= 0.05

    return round(min(1.0, max(0.0, 0.65 * title_overlap + 0.35 * overall_overlap - penalty)), 3)


def search_soundcloud(
    query: str,
    limit: int = 6,
    *,
    rank_title: str = "",
    rank_artist: str = "",
) -> list[dict[str, Any]]:
    """Search SoundCloud tracks using yt-dlp's built-in scsearch extractor."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return []

    opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "extract_flat": True,
        "socket_timeout": 15,
    }
    search_spec = f"scsearch{max(1, min(limit, 12))}:{cleaned_query}"
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(search_spec, download=False)

    entries = (info or {}).get("entries") or []
    results: list[dict[str, Any]] = []
    for entry in entries:
        if not entry:
            continue
        url = entry.get("webpage_url") or entry.get("url") or ""
        if not url:
            continue
        if not url.startswith("http"):
            continue
        item = {
            "id": str(entry.get("id") or ""),
            "title": entry.get("title") or "بدون عنوان",
            "artist": entry.get("uploader") or entry.get("channel") or "",
            "soundcloud_url": url,
            "artwork_url": _clean_artwork(entry),
            "duration_sec": round(float(entry.get("duration") or 0.0), 1),
            "view_count": entry.get("view_count") or 0,
            "like_count": entry.get("like_count") or 0,
        }
        if rank_title or rank_artist:
            item["match_score"] = _score_candidate(rank_title, rank_artist, item)
        results.append(item)

    if rank_title or rank_artist:
        results.sort(
            key=lambda x: (x.get("match_score", 0.0), x.get("view_count", 0)),
            reverse=True,
        )
    return results


def resolve_soundcloud_urls(url: str, max_tracks: int = 15) -> list[dict[str, Any]]:
    """
    Resolve a SoundCloud single track, playlist/set, or profile URL into track entries.
    Returns list of metadata dicts containing at least soundcloud_url & title.
    """
    cleaned = url.strip()
    if not is_valid_soundcloud_url(cleaned):
        raise ValueError("الرابط لازم يكون رابط SoundCloud صحيح.")

    opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "extract_flat": "in_playlist",
        "playlistend": max(1, min(max_tracks, 50)),
        "socket_timeout": 20,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(cleaned, download=False)

    if not info:
        raise ValueError("تعذر قراءة بيانات الرابط من SoundCloud.")

    entries = info.get("entries")
    if entries is None:
        return [
            {
                "title": info.get("title") or "تراك من SoundCloud",
                "artist": info.get("uploader") or info.get("channel") or "",
                "soundcloud_url": info.get("webpage_url") or cleaned,
                "artwork_url": _clean_artwork(info),
                "duration_sec": round(float(info.get("duration") or 0.0), 1),
            }
        ]

    resolved: list[dict[str, Any]] = []
    for entry in entries:
        if not entry:
            continue
        entry_url = entry.get("webpage_url") or entry.get("url") or ""
        if not entry_url or not entry_url.startswith("http"):
            continue
        resolved.append(
            {
                "title": entry.get("title") or "تراك من SoundCloud",
                "artist": entry.get("uploader") or entry.get("channel") or "",
                "soundcloud_url": entry_url,
                "artwork_url": _clean_artwork(entry),
                "duration_sec": round(float(entry.get("duration") or 0.0), 1),
            }
        )
        if len(resolved) >= max_tracks:
            break
    return resolved


def download_soundcloud_track(url: str, out_dir: Path) -> tuple[Path, dict[str, Any]]:
    """Download a single SoundCloud track to out_dir and return (audio_path, metadata)."""
    if not is_valid_soundcloud_url(url):
        raise ValueError("رابط SoundCloud غير صالح.")

    out_dir.mkdir(parents=True, exist_ok=True)
    opts = {
        "quiet": True,
        "no_warnings": True,
        "format": "bestaudio/best",
        "outtmpl": str(out_dir / "%(id)s.%(ext)s"),
        "noplaylist": True,
        "socket_timeout": 25,
        "retries": 2,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        try:
            info = ydl.extract_info(url.strip(), download=True)
        except Exception as exc:
            msg = str(exc)
            if "DRM protected" in msg or "drm" in msg.lower():
                raise RuntimeError(
                    "التراك ده محمي بـ DRM من SoundCloud ومش متاح للسحب المحلي — لكن يظل قابل للتعرف عليه عبر Shazam."
                ) from exc
            raise
        filename = Path(ydl.prepare_filename(info))

    # Fallback in case yt-dlp picked a different extension
    if not filename.exists():
        files = [p for p in out_dir.iterdir() if p.is_file()]
        if not files:
            raise RuntimeError("فشل تحميل ملف الصوت من SoundCloud.")
        filename = files[0]

    meta = {
        "title": info.get("title") or "تراك من SoundCloud",
        "artist": info.get("uploader") or info.get("channel") or "",
        "soundcloud_url": info.get("webpage_url") or url.strip(),
        "artwork_url": _clean_artwork(info),
        "duration_sec": round(float(info.get("duration") or 0.0), 1),
    }
    return filename, meta

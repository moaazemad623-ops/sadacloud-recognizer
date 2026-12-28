import asyncio
from pathlib import Path
import tempfile
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .audio_utils import AudioDecodeError, decode_audio_to_pcm, get_audio_duration
from .config import (
    DEFAULT_PLAYLIST_MAX_TRACKS,
    FRONTEND_DIR,
    MAX_UPLOAD_MB,
    SAMPLE_RATE,
)
from .database import FingerprintDB
from .fingerprint import generate_fingerprints
from .recognizer import run_hybrid_recognition
from .soundcloud_service import (
    download_soundcloud_track,
    is_valid_soundcloud_url,
    resolve_soundcloud_urls,
    search_soundcloud,
)

app = FastAPI(title="صدى كلاود — SoundCloud Hybrid Recognizer", version="1.0.0")
db = FingerprintDB()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class IndexSoundCloudRequest(BaseModel):
    url: str = Field(..., min_length=8)
    max_tracks: int = Field(default=DEFAULT_PLAYLIST_MAX_TRACKS, ge=1, le=40)
    skip_existing: bool = True


class SearchSoundCloudRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=180)
    limit: int = Field(default=6, ge=1, le=12)


async def _save_upload_limited(upload: UploadFile, dest: Path) -> int:
    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    total = 0
    with dest.open("wb") as f:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"حجم الملف أكبر من الحد المسموح ({MAX_UPLOAD_MB} MB).",
                )
            f.write(chunk)
    return total


def _index_local_file(
    file_path: Path,
    *,
    title: str,
    artist: str,
    soundcloud_url: str,
    artwork_url: str,
    source_type: str,
    duration_hint: float = 0.0,
) -> dict[str, Any]:
    samples = decode_audio_to_pcm(file_path, sample_rate=SAMPLE_RATE)
    duration_sec = duration_hint or get_audio_duration(file_path) or (samples.size / SAMPLE_RATE)
    fingerprints = generate_fingerprints(samples, sample_rate=SAMPLE_RATE)
    if len(fingerprints) < 15:
        raise ValueError("الملف الصوتي قصير أو صامت ولا يحتوي على بصمات كافية.")
    return db.add_track_with_fingerprints(
        title=title,
        artist=artist,
        soundcloud_url=soundcloud_url,
        artwork_url=artwork_url,
        duration_sec=duration_sec,
        source_type=source_type,
        fingerprints=fingerprints,
    )


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"ok": True, "stats": db.get_stats()}


@app.get("/api/stats")
def get_stats() -> dict[str, Any]:
    return db.get_stats()


@app.post("/api/recognize")
async def recognize_clip(
    audio: UploadFile = File(...),
    mode: str = Form("hybrid"),
) -> dict[str, Any]:
    suffix = Path(audio.filename or "clip.webm").suffix or ".webm"
    with tempfile.TemporaryDirectory(prefix="sc_rec_") as tmp:
        tmp_dir = Path(tmp)
        input_path = tmp_dir / f"query{suffix}"
        size = await _save_upload_limited(audio, input_path)
        if size < 512:
            raise HTTPException(status_code=400, detail="الملف الصوتي فارغ أو غير صالح.")

        try:
            return await run_hybrid_recognition(
                db=db,
                audio_path=input_path,
                work_dir=tmp_dir,
                query_name=audio.filename or "تسجيل من الميكروفون",
                mode=mode,
            )
        except AudioDecodeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/tracks")
def list_tracks(search: str = Query(default="")) -> dict[str, Any]:
    tracks = db.list_tracks(search=search)
    return {"tracks": tracks, "stats": db.get_stats()}


@app.delete("/api/tracks/{track_id}")
def delete_track(track_id: int) -> dict[str, Any]:
    deleted = db.delete_track(track_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="التراك غير موجود.")
    return {"deleted": True, "stats": db.get_stats()}


@app.post("/api/index/upload")
async def index_uploaded_track(
    audio: UploadFile = File(...),
    title: str = Form(""),
    artist: str = Form(""),
    soundcloud_url: str = Form(""),
) -> dict[str, Any]:
    clean_url = soundcloud_url.strip()
    if clean_url and not is_valid_soundcloud_url(clean_url):
        raise HTTPException(status_code=400, detail="رابط SoundCloud غير صحيح.")

    raw_name = Path(audio.filename or "track").stem
    final_title = title.strip() or raw_name
    suffix = Path(audio.filename or "track.mp3").suffix or ".mp3"

    with tempfile.TemporaryDirectory(prefix="sc_idx_up_") as tmp:
        input_path = Path(tmp) / f"upload{suffix}"
        await _save_upload_limited(audio, input_path)
        try:
            track = await asyncio.to_thread(
                _index_local_file,
                input_path,
                title=final_title,
                artist=artist.strip(),
                soundcloud_url=clean_url,
                artwork_url="",
                source_type="upload",
            )
        except (AudioDecodeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {"track": track, "stats": db.get_stats()}


@app.post("/api/index/soundcloud")
async def index_soundcloud_url(payload: IndexSoundCloudRequest) -> dict[str, Any]:
    if not is_valid_soundcloud_url(payload.url):
        raise HTTPException(status_code=400, detail="الرابط لازم يكون رابط SoundCloud صحيح.")

    try:
        entries = await asyncio.to_thread(
            resolve_soundcloud_urls, payload.url, payload.max_tracks
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"تعذر قراءة الرابط من SoundCloud: {exc}",
        ) from exc

    if not entries:
        raise HTTPException(status_code=404, detail="ملقيناش تراكات داخل الرابط ده.")

    indexed: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    failed: list[dict[str, str]] = []

    for entry in entries:
        sc_url = entry["soundcloud_url"]
        if payload.skip_existing and db.find_track_by_url(sc_url):
            skipped.append({"title": entry["title"], "url": sc_url})
            continue

        with tempfile.TemporaryDirectory(prefix="sc_dl_") as tmp:
            try:
                audio_path, meta = await asyncio.to_thread(
                    download_soundcloud_track, sc_url, Path(tmp)
                )
                track = await asyncio.to_thread(
                    _index_local_file,
                    audio_path,
                    title=meta["title"],
                    artist=meta["artist"],
                    soundcloud_url=meta["soundcloud_url"],
                    artwork_url=meta["artwork_url"] or entry.get("artwork_url", ""),
                    source_type="soundcloud",
                    duration_hint=meta["duration_sec"],
                )
                indexed.append(track)
            except Exception as exc:
                failed.append(
                    {
                        "title": entry["title"],
                        "url": sc_url,
                        "error": str(exc)[:180],
                    }
                )

    return {
        "indexed": indexed,
        "skipped": skipped,
        "failed": failed,
        "total_found": len(entries),
        "stats": db.get_stats(),
    }


@app.post("/api/search-soundcloud")
async def api_search_soundcloud(payload: SearchSoundCloudRequest) -> dict[str, Any]:
    try:
        results = await asyncio.to_thread(search_soundcloud, payload.query, payload.limit)
        return {"results": results}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"تعذر البحث في SoundCloud: {exc}") from exc


@app.get("/api/history")
def get_history(limit: int = Query(default=40, ge=1, le=100)) -> dict[str, Any]:
    return {"history": db.list_history(limit=limit)}


@app.delete("/api/history")
def clear_history() -> dict[str, Any]:
    db.clear_history()
    return {"cleared": True}


# Serve static frontend assets
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index():
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="واجهة التطبيق غير موجودة.")
    return FileResponse(index_file)

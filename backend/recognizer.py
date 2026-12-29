import asyncio
from pathlib import Path
import time
from typing import Any

from .audio_utils import convert_to_wav, decode_audio_to_pcm, get_audio_duration
from .config import (
    LOCAL_MATCH_MIN_ALIGNED,
    LOCAL_MATCH_MIN_COHERENCE,
    LOCAL_MATCH_MIN_CONFIDENCE,
    SAMPLE_RATE,
    SHAZAM_CLIP_MAX_SEC,
)
from .database import FingerprintDB
from .fingerprint import align_matches, generate_fingerprints
from .shazam_service import recognize_with_shazam
from .soundcloud_service import search_soundcloud


async def run_hybrid_recognition(
    *,
    db: FingerprintDB,
    audio_path: Path,
    work_dir: Path,
    query_name: str,
    mode: str = "hybrid",
) -> dict[str, Any]:
    """
    Hybrid audio recognition pipeline:
      1. Local constellation Audio Fingerprinting against indexed SoundCloud/custom tracks
      2. ShazamIO fallback recognition + automatic SoundCloud track lookup
    """
    started = time.perf_counter()
    steps: list[dict[str, str]] = []
    mode = mode if mode in ("hybrid", "local", "shazam") else "hybrid"

    # Decode clip once for duration sanity and optional local fingerprinting
    samples = await asyncio.to_thread(decode_audio_to_pcm, audio_path, SAMPLE_RATE, 30.0)
    clip_duration_sec = round(float(samples.size / SAMPLE_RATE), 1)
    if clip_duration_sec < 1.0:
        return {
            "matched": False,
            "method": "none",
            "mode": mode,
            "clip_duration_sec": clip_duration_sec,
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
            "message": "المقطع قصير جداً. جرّب تسجل أو ترفع مقطع 4 ثواني على الأقل.",
            "pipeline_steps": steps,
            "soundcloud_results": [],
        }

    # --- STEP 1: Local Audio Fingerprinting ---
    local_best_info: dict[str, Any] | None = None
    if mode in ("hybrid", "local"):
        stats = db.get_stats()
        if stats["track_count"] == 0:
            steps.append(
                {
                    "step": "local_fingerprint",
                    "status": "skipped",
                    "detail": "مكتبة البصمات المحلية فاضية حالياً — أضف تراكات أو بلاي ليست من SoundCloud لتفعيل المطابقة المحلية.",
                }
            )
        else:
            q_hashes = await asyncio.to_thread(generate_fingerprints, samples, SAMPLE_RATE)
            db_rows = await asyncio.to_thread(
                db.query_fingerprints, [h for h, _ in q_hashes]
            )
            matches = align_matches(q_hashes, db_rows, sample_rate=SAMPLE_RATE, top_k=5)

            if matches:
                top = matches[0]
                is_strong = (
                    top.aligned_hashes >= LOCAL_MATCH_MIN_ALIGNED
                    and top.coherence >= LOCAL_MATCH_MIN_COHERENCE
                    and top.confidence >= LOCAL_MATCH_MIN_CONFIDENCE
                )
                track_map = db.get_tracks_by_ids([m.track_id for m in matches])
                top_track = track_map.get(top.track_id)

                if is_strong and top_track:
                    steps.append(
                        {
                            "step": "local_fingerprint",
                            "status": "matched",
                            "detail": (
                                f"تم التطابق محلياً بنسبة {int(top.confidence * 100)}% "
                                f"({top.aligned_hashes} بصمة متطابقة زمنياً من {len(q_hashes)})."
                            ),
                        }
                    )

                    # Also assemble runner-up local matches if any
                    alternatives = []
                    for m in matches[1:]:
                        tr = track_map.get(m.track_id)
                        if tr and m.aligned_hashes >= 8:
                            alternatives.append(
                                {
                                    "title": tr["title"],
                                    "artist": tr["artist"],
                                    "soundcloud_url": tr["soundcloud_url"],
                                    "artwork_url": tr["artwork_url"],
                                    "duration_sec": tr["duration_sec"],
                                    "match_score": m.confidence,
                                    "offset_sec": m.offset_sec,
                                    "is_local": True,
                                }
                            )

                    # If local track has no SoundCloud URL, run a quick SoundCloud search for convenience
                    sc_results = list(alternatives)
                    if not top_track["soundcloud_url"]:
                        try:
                            found = await asyncio.to_thread(
                                search_soundcloud,
                                f"{top_track['artist']} {top_track['title']}".strip(),
                                4,
                                rank_title=top_track["title"],
                                rank_artist=top_track["artist"],
                            )
                            sc_results.extend(found)
                            steps.append(
                                {
                                    "step": "soundcloud_lookup",
                                    "status": "ok" if found else "miss",
                                    "detail": (
                                        f"تم إيجاد {len(found)} نتيجة مطابقة على SoundCloud."
                                        if found
                                        else "مفيش نتائج مباشرة على SoundCloud."
                                    ),
                                }
                            )
                        except Exception:
                            pass

                    primary_url = top_track["soundcloud_url"] or (
                        sc_results[0]["soundcloud_url"] if sc_results else ""
                    )

                    db.add_history(
                        query_name=query_name,
                        matched=True,
                        method="local_fingerprint",
                        title=top_track["title"],
                        artist=top_track["artist"],
                        soundcloud_url=primary_url,
                        artwork_url=top_track["artwork_url"],
                        confidence=top.confidence,
                        offset_sec=top.offset_sec,
                    )

                    return {
                        "matched": True,
                        "method": "local_fingerprint",
                        "mode": mode,
                        "clip_duration_sec": clip_duration_sec,
                        "elapsed_ms": int((time.perf_counter() - started) * 1000),
                        "track": {
                            "id": top_track["id"],
                            "title": top_track["title"],
                            "artist": top_track["artist"],
                            "soundcloud_url": primary_url,
                            "artwork_url": top_track["artwork_url"],
                            "duration_sec": top_track["duration_sec"],
                            "confidence": top.confidence,
                            "aligned_hashes": top.aligned_hashes,
                            "query_hashes": len(q_hashes),
                            "coherence": top.coherence,
                            "offset_sec": top.offset_sec,
                            "source_type": top_track["source_type"],
                        },
                        "soundcloud_results": sc_results,
                        "pipeline_steps": steps,
                    }

                local_best_info = {
                    "aligned": top.aligned_hashes,
                    "confidence": top.confidence,
                }
                steps.append(
                    {
                        "step": "local_fingerprint",
                        "status": "miss",
                        "detail": (
                            f"مفيش تطابق قوي محلياً (أعلى نتيجة: {top.aligned_hashes} بصمة متطابقة، "
                            f"ثقة {int(top.confidence * 100)}%)."
                        ),
                    }
                )
            else:
                steps.append(
                    {
                        "step": "local_fingerprint",
                        "status": "miss",
                        "detail": f"تم استخراج {len(q_hashes)} بصمة ومفيش تطابق في المكتبة المحلية.",
                    }
                )

    # If user requested local-only mode, stop here
    if mode == "local":
        db.add_history(query_name=query_name, matched=False, method="local_fingerprint")
        return {
            "matched": False,
            "method": "local_fingerprint",
            "mode": mode,
            "clip_duration_sec": clip_duration_sec,
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
            "message": "المقطع غير موجود في مكتبة البصمات المحلية. جرّب الوضع المدمج أو أضف التراك للمكتبة.",
            "local_hint": local_best_info,
            "pipeline_steps": steps,
            "soundcloud_results": [],
        }

    # --- STEP 2: ShazamIO Recognition (Multi-Segment) + SoundCloud Search ---
    shazam_track: dict[str, Any] | None = None
    shazam_error = ""
    total_media_dur = await asyncio.to_thread(get_audio_duration, audio_path)
    if total_media_dur <= 0:
        total_media_dur = clip_duration_sec

    # Try start (0s), and if needed, middle & late segments for longer videos/clips
    offsets_to_try: list[float] = [0.0]
    if total_media_dur >= 20.0:
        offsets_to_try.append(round(max(8.0, total_media_dur * 0.45 - 6.0), 1))
    if total_media_dur >= 42.0:
        offsets_to_try.append(round(max(20.0, total_media_dur * 0.78 - 6.0), 1))

    matched_segment_offset = 0.0
    for idx, seg_start in enumerate(offsets_to_try):
        try:
            wav_path = work_dir / f"shazam_clip_{idx}.wav"
            await asyncio.to_thread(
                convert_to_wav,
                audio_path,
                wav_path,
                SHAZAM_CLIP_MAX_SEC,
                44100,
                seg_start,
            )
            shazam_track = await recognize_with_shazam(wav_path)
            if shazam_track:
                matched_segment_offset = seg_start
                break
        except asyncio.TimeoutError:
            shazam_error = "انتهت مهلة الاتصال بـ Shazam."
            break
        except Exception as exc:
            shazam_error = f"تعذر الاتصال بـ Shazam ({exc.__class__.__name__})."
            if idx == 0:
                break

    if not shazam_track:
        steps.append(
            {
                "step": "shazam",
                "status": "error" if shazam_error else "miss",
                "detail": shazam_error or "Shazam مقدرش يتعرف على المقطع — قد يكون ريمكس حصري أو غير مشهور.",
            }
        )
        db.add_history(query_name=query_name, matched=False, method="none")
        return {
            "matched": False,
            "method": "none",
            "mode": mode,
            "clip_duration_sec": clip_duration_sec,
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
            "message": (
                shazam_error
                or "مقدرناش نتعرف على المقطع. لو هو ريمكس أو تراك حصري على SoundCloud، ضيف البلاي ليست بتاعته في «مكتبة البصمات» وهيتعرف عليه فوراً!"
            ),
            "pipeline_steps": steps,
            "soundcloud_results": [],
        }

    steps.append(
        {
            "step": "shazam",
            "status": "matched",
            "detail": f"Shazam تعرّف على الأغنية: «{shazam_track['title']}» — {shazam_track['artist']}.",
        }
    )

    sc_results: list[dict[str, Any]] = []
    clean_title = "".join(ch for ch in shazam_track["title"] if ch.isalnum() or ch.isspace() or ch in "-_").strip()
    clean_artist = "".join(ch for ch in shazam_track["artist"] if ch.isalnum() or ch.isspace() or ch in "-_").strip()
    sc_query = f"{clean_artist} {clean_title}".strip()
    try:
        sc_results = await asyncio.to_thread(
            search_soundcloud,
            sc_query,
            6,
            rank_title=clean_title or shazam_track["title"],
            rank_artist=clean_artist or shazam_track["artist"],
        )
        if not sc_results and clean_title and clean_title != sc_query:
            sc_results = await asyncio.to_thread(
                search_soundcloud,
                clean_title,
                6,
                rank_title=clean_title,
                rank_artist=clean_artist,
            )
        steps.append(
            {
                "step": "soundcloud_lookup",
                "status": "ok" if sc_results else "miss",
                "detail": (
                    f"تم العثور على {len(sc_results)} نتيجة مطابقة على SoundCloud."
                    if sc_results
                    else "الأغنية اتعرفت، لكن لم نجد تطابق مباشر في بحث SoundCloud."
                ),
            }
        )
    except Exception as exc:
        steps.append(
            {
                "step": "soundcloud_lookup",
                "status": "error",
                "detail": f"تعذر البحث في SoundCloud مؤقتاً ({exc.__class__.__name__}).",
            }
        )

    top_sc = sc_results[0] if sc_results else None
    primary_url = top_sc["soundcloud_url"] if top_sc else ""
    artwork = shazam_track["artwork_url"] or (top_sc["artwork_url"] if top_sc else "")
    match_conf = max(0.75, float(top_sc.get("match_score", 0.85))) if top_sc else 0.85

    db.add_history(
        query_name=query_name,
        matched=True,
        method="shazam_soundcloud",
        title=shazam_track["title"],
        artist=shazam_track["artist"],
        soundcloud_url=primary_url,
        artwork_url=artwork,
        confidence=match_conf,
        offset_sec=0.0,
    )

    return {
        "matched": True,
        "method": "shazam_soundcloud",
        "mode": mode,
        "clip_duration_sec": clip_duration_sec,
        "elapsed_ms": int((time.perf_counter() - started) * 1000),
        "track": {
            "title": shazam_track["title"],
            "artist": shazam_track["artist"],
            "soundcloud_url": primary_url,
            "artwork_url": artwork,
            "duration_sec": top_sc["duration_sec"] if top_sc else 0.0,
            "genre": shazam_track.get("genre", ""),
            "album": shazam_track.get("album", ""),
            "year": shazam_track.get("year", ""),
            "shazam_url": shazam_track.get("shazam_url", ""),
            "confidence": round(match_conf, 3),
            "offset_sec": 0.0,
        },
        "soundcloud_results": sc_results,
        "pipeline_steps": steps,
    }

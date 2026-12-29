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
)
from .database import FingerprintDB
from .fingerprint import align_matches, generate_fingerprints
from .quran_service import match_quran_ayah, transcribe_arabic_wav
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
    Hybrid Quran Recitation Recognition Pipeline:
      1. Local constellation Audio Fingerprinting (identifies exact Reciter + Surah + timestamp)
      2. Arabic Speech Recognition + Fuzzy Quran Ayah Matching (works for ANY reciter)
    """
    started = time.perf_counter()
    steps: list[dict[str, str]] = []
    # Accept legacy "shazam" value cleanly as "quran"
    if mode == "shazam":
        mode = "quran"
    mode = mode if mode in ("hybrid", "local", "quran") else "hybrid"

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

    # --- STEP 1: Local Audio Fingerprinting (Exact Reciter + Timestamp) ---
    local_best_info: dict[str, Any] | None = None
    if mode in ("hybrid", "local"):
        stats = db.get_stats()
        if stats["track_count"] == 0:
            steps.append(
                {
                    "step": "local_fingerprint",
                    "status": "skipped",
                    "detail": "مكتبة البصمات المحلية فاضية حالياً — أضف تلاوات لقراءك المفضلين لتحديد القارئ والثانية تلقائياً.",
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
                                f"تم تطابق التلاوة محلياً بنسبة {int(top.confidence * 100)}% "
                                f"({top.aligned_hashes} بصمة متطابقة زمنياً)."
                            ),
                        }
                    )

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

                    db.add_history(
                        query_name=query_name,
                        matched=True,
                        method="local_fingerprint",
                        title=top_track["title"],
                        artist=top_track["artist"],
                        soundcloud_url=top_track["soundcloud_url"],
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
                            "soundcloud_url": top_track["soundcloud_url"],
                            "artwork_url": top_track["artwork_url"],
                            "duration_sec": top_track["duration_sec"],
                            "confidence": top.confidence,
                            "aligned_hashes": top.aligned_hashes,
                            "query_hashes": len(q_hashes),
                            "coherence": top.coherence,
                            "offset_sec": top.offset_sec,
                            "source_type": top_track["source_type"],
                        },
                        "soundcloud_results": alternatives,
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
                            f"مفيش تطابق قوي في المكتبة المحلية (أعلى نتيجة: {top.aligned_hashes} بصمة)."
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

    if mode == "local":
        db.add_history(query_name=query_name, matched=False, method="local_fingerprint")
        return {
            "matched": False,
            "method": "local_fingerprint",
            "mode": mode,
            "clip_duration_sec": clip_duration_sec,
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
            "message": "التلاوة غير موجودة في مكتبة البصمات المحلية. جرّب الوضع المدمج للتعرف على السورة والآية تلقائياً.",
            "local_hint": local_best_info,
            "pipeline_steps": steps,
            "soundcloud_results": [],
        }

    # --- STEP 2: Multi-Segment Arabic Speech Recognition + Quran Ayah Matching ---
    total_media_dur = await asyncio.to_thread(get_audio_duration, audio_path)
    if total_media_dur <= 0:
        total_media_dur = clip_duration_sec

    offsets_to_try: list[float] = [0.0]
    if total_media_dur >= 20.0:
        offsets_to_try.append(round(max(8.0, total_media_dur * 0.45 - 6.0), 1))
    if total_media_dur >= 42.0:
        offsets_to_try.append(round(max(20.0, total_media_dur * 0.78 - 6.0), 1))

    quran_match: dict[str, Any] | None = None
    last_transcript = ""
    asr_error = ""

    for idx, seg_start in enumerate(offsets_to_try):
        try:
            wav_path = work_dir / f"quran_clip_{idx}.wav"
            await asyncio.to_thread(
                convert_to_wav,
                audio_path,
                wav_path,
                16.0,
                16000,
                seg_start,
            )
            transcript = await asyncio.to_thread(transcribe_arabic_wav, wav_path)
            if transcript:
                last_transcript = transcript
                matched = await asyncio.to_thread(match_quran_ayah, transcript)
                if matched:
                    quran_match = matched
                    break
        except Exception as exc:
            asr_error = f"تعذر تحليل الصوت ({exc.__class__.__name__})."
            if idx == 0:
                break

    if not quran_match:
        detail = (
            asr_error
            or (
                f"تم التقاط النص: «{last_transcript}» لكن لم يطابق آية بدقة كافية."
                if last_transcript
                else "لم يتم التقاط صوت تلاوة واضح — حاول تقليل الضوضاء أو إرسال مقطع أوضح."
            )
        )
        steps.append({"step": "quran_asr", "status": "error" if asr_error else "miss", "detail": detail})
        db.add_history(query_name=query_name, matched=False, method="none")
        return {
            "matched": False,
            "method": "none",
            "mode": mode,
            "clip_duration_sec": clip_duration_sec,
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
            "message": detail,
            "pipeline_steps": steps,
            "soundcloud_results": [],
        }

    steps.append(
        {
            "step": "quran_asr",
            "status": "matched",
            "detail": (
                f"تم التعرف على {quran_match['surah_name']} — الآية {quran_match['ayah_label']} "
                f"(النص الملتقط: «{quran_match['transcribed_text']}»)."
            ),
        }
    )

    # Search SoundCloud for recitations of this Surah
    sc_results: list[dict[str, Any]] = []
    try:
        sc_results = await asyncio.to_thread(
            search_soundcloud,
            f"تلاوة {quran_match['surah_name']}",
            5,
        )
        steps.append(
            {
                "step": "soundcloud_lookup",
                "status": "ok" if sc_results else "miss",
                "detail": (
                    f"تم إيجاد {len(sc_results)} تلاوة للسورة على SoundCloud."
                    if sc_results
                    else "يمكنك قراءة الآية مباشرة على Quran.com."
                ),
            }
        )
    except Exception:
        pass

    title_display = f"{quran_match['surah_name']} — الآية {quran_match['ayah_label']}"
    primary_sc = sc_results[0]["soundcloud_url"] if sc_results else ""

    db.add_history(
        query_name=query_name,
        matched=True,
        method="quran_asr",
        title=title_display,
        artist=quran_match["ayah_text"][:140],
        soundcloud_url=primary_sc or quran_match["quran_url"],
        artwork_url="",
        confidence=quran_match["confidence"],
        offset_sec=0.0,
    )

    return {
        "matched": True,
        "method": "quran_asr",
        "mode": mode,
        "clip_duration_sec": clip_duration_sec,
        "elapsed_ms": int((time.perf_counter() - started) * 1000),
        "track": {
            "title": title_display,
            "artist": quran_match["ayah_text"],
            "surah_number": quran_match["surah_number"],
            "surah_name": quran_match["surah_name"],
            "ayah_label": quran_match["ayah_label"],
            "ayah_text": quran_match["ayah_text"],
            "transcribed_text": quran_match["transcribed_text"],
            "quran_url": quran_match["quran_url"],
            "soundcloud_url": primary_sc,
            "artwork_url": "",
            "duration_sec": 0.0,
            "confidence": quran_match["confidence"],
            "offset_sec": 0.0,
        },
        "soundcloud_results": sc_results,
        "pipeline_steps": steps,
    }

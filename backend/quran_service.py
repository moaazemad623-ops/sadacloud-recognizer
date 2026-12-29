from difflib import SequenceMatcher
from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Any

import speech_recognition as sr

from .config import DATA_DIR

QURAN_JSON_PATH = DATA_DIR / "quran_clean.json"

_ARABIC_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
_NON_ARABIC_WORDS = re.compile(r"[^\u0621-\u064A\s]+")


def normalize_arabic(text: str) -> str:
    """Normalize Arabic text for resilient fuzzy Quranic ayah matching."""
    t = _ARABIC_DIACRITICS.sub("", text or "")
    t = (
        t.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ٱ", "ا")
        .replace("ى", "ي")
        .replace("ة", "ه")
        .replace("ؤ", "و")
        .replace("ئ", "ي")
    )
    t = _NON_ARABIC_WORDS.sub(" ", t)
    return " ".join(t.split())


@lru_cache(maxsize=1)
def _load_quran_index() -> list[dict[str, Any]]:
    """Load cached clean Quran JSON and precompute normalized ayah tokens."""
    if not QURAN_JSON_PATH.exists():
        raise FileNotFoundError(
            f"ملف نص القرآن غير موجود: {QURAN_JSON_PATH}"
        )
    surahs = json.loads(QURAN_JSON_PATH.read_text(encoding="utf-8"))
    entries: list[dict[str, Any]] = []
    for surah in surahs:
        s_num = int(surah["number"])
        s_name = surah["name"]
        ayahs = surah["ayahs"]
        for i, ayah in enumerate(ayahs):
            norm = normalize_arabic(ayah["text"])
            tokens = set(norm.split())
            entries.append(
                {
                    "surah_number": s_num,
                    "surah_name": s_name,
                    "ayah_number": int(ayah["num"]),
                    "ayah_end": int(ayah["num"]),
                    "ayah_text": ayah["text"],
                    "norm": norm,
                    "tokens": tokens,
                }
            )
            # Also index 2-ayah consecutive windows for short ayahs
            if i + 1 < len(ayahs) and len(tokens) <= 9:
                next_ayah = ayahs[i + 1]
                combined_text = f"{ayah['text']} ۝ {next_ayah['text']}"
                combined_norm = normalize_arabic(f"{ayah['text']} {next_ayah['text']}")
                entries.append(
                    {
                        "surah_number": s_num,
                        "surah_name": s_name,
                        "ayah_number": int(ayah["num"]),
                        "ayah_end": int(next_ayah["num"]),
                        "ayah_text": combined_text,
                        "norm": combined_norm,
                        "tokens": set(combined_norm.split()),
                    }
                )
    return entries


def transcribe_arabic_wav(wav_path: str | Path) -> str:
    """Transcribe an Arabic WAV clip using Google Web Speech (no API key required)."""
    recognizer = sr.Recognizer()
    with sr.AudioFile(str(wav_path)) as source:
        audio_data = recognizer.record(source)
    try:
        return recognizer.recognize_google(audio_data, language="ar-SA").strip()
    except sr.UnknownValueError:
        return ""


def match_quran_ayah(transcribed_text: str) -> dict[str, Any] | None:
    """Find the best matching Surah & Ayah from transcribed Arabic recitation text."""
    q_norm = normalize_arabic(transcribed_text)
    q_words = q_norm.split()
    if len(q_words) < 2:
        return None

    q_tokens = set(q_words)
    entries = _load_quran_index()

    # Fast token-overlap prefilter across all ~10k entries
    candidates: list[tuple[float, dict[str, Any]]] = []
    for entry in entries:
        overlap = len(q_tokens & entry["tokens"])
        if overlap == 0:
            continue
        # Quick recall + precision score
        recall = overlap / max(len(q_tokens), 1)
        if overlap >= 2 or recall >= 0.45:
            candidates.append((recall, entry))

    if not candidates:
        return None

    candidates.sort(key=lambda x: x[0], reverse=True)
    top_candidates = [e for _, e in candidates[:60]]

    best_score = 0.0
    best_entry: dict[str, Any] | None = None

    for entry in top_candidates:
        target = entry["norm"]
        # Exact substring containment gets a high boost (common when clip starts mid-ayah)
        if q_norm in target:
            score = 0.94 + min(0.05, len(q_words) * 0.005)
        elif target in q_norm:
            score = 0.92
        else:
            seq_ratio = SequenceMatcher(None, q_norm, target).ratio()
            token_recall = len(q_tokens & entry["tokens"]) / max(len(q_tokens), 1)
            token_jaccard = len(q_tokens & entry["tokens"]) / max(len(q_tokens | entry["tokens"]), 1)
            score = max(seq_ratio, 0.65 * token_recall + 0.35 * token_jaccard)

        # Slight preference for single ayah over 2-ayah window on ties
        if entry["ayah_number"] == entry["ayah_end"]:
            score += 0.01

        if score > best_score:
            best_score = score
            best_entry = entry

    if not best_entry or best_score < 0.48:
        return None

    ayah_label = (
        f"{best_entry['ayah_number']}"
        if best_entry["ayah_number"] == best_entry["ayah_end"]
        else f"{best_entry['ayah_number']}-{best_entry['ayah_end']}"
    )

    return {
        "surah_number": best_entry["surah_number"],
        "surah_name": best_entry["surah_name"],
        "ayah_number": best_entry["ayah_number"],
        "ayah_end": best_entry["ayah_end"],
        "ayah_label": ayah_label,
        "ayah_text": best_entry["ayah_text"],
        "transcribed_text": transcribed_text,
        "confidence": round(min(0.99, best_score), 3),
        "quran_url": f"https://quran.com/{best_entry['surah_number']}/{best_entry['ayah_number']}",
    }

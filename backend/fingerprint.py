from collections import Counter, defaultdict
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.signal import stft

from .config import (
    FAN_VALUE,
    FFT_WINDOW,
    HOP_LENGTH,
    MAX_FREQ_DELTA,
    MAX_FREQ_HZ,
    MAX_HASH_TIME_DELTA,
    MAX_PEAKS_PER_SECOND,
    MIN_FREQ_HZ,
    MIN_HASH_TIME_DELTA,
    PEAK_NEIGHBORHOOD_FREQ,
    PEAK_NEIGHBORHOOD_TIME,
    SAMPLE_RATE,
)


@dataclass(frozen=True)
class FingerprintMatch:
    track_id: int
    aligned_hashes: int
    total_candidate_hashes: int
    offset_frames: int
    offset_sec: float
    coherence: float
    confidence: float


def compute_spectrogram_peaks(
    samples: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
) -> list[tuple[int, int]]:
    """
    Compute constellation map peaks (time_frame, freq_bin) from mono float32 PCM.
    Uses peak normalization + band-limited STFT + local 2D maximum filtering.
    """
    if samples.size < FFT_WINDOW:
        return []

    # Remove DC offset and normalize peak amplitude so quiet mic clips behave consistently
    centered = samples.astype(np.float32) - float(np.mean(samples))
    peak_amp = float(np.max(np.abs(centered)))
    if peak_amp < 1e-5:
        return []
    normalized = centered / peak_amp

    freqs, _, zxx = stft(
        normalized,
        fs=sample_rate,
        window="hann",
        nperseg=FFT_WINDOW,
        noverlap=FFT_WINDOW - HOP_LENGTH,
        boundary=None,
        padded=False,
    )

    magnitude = np.abs(zxx)
    # Focus on music-rich frequencies where speaker/mic distortion is lowest
    freq_mask = (freqs >= MIN_FREQ_HZ) & (freqs <= MAX_FREQ_HZ)
    band_mag = magnitude[freq_mask, :]
    if band_mag.shape[0] == 0 or band_mag.shape[1] == 0:
        return []

    # Log-magnitude spectrum (in dB-like units)
    eps = 1e-8
    log_spec = 20.0 * np.log10(band_mag + eps)

    # Adaptive floor: keeps strong local landmarks while rejecting silence/noise floor
    global_max = float(np.max(log_spec))
    median_val = float(np.median(log_spec))
    amp_threshold = max(median_val + 11.0, global_max - 46.0)

    local_max = maximum_filter(
        log_spec,
        size=(PEAK_NEIGHBORHOOD_FREQ, PEAK_NEIGHBORHOOD_TIME),
        mode="constant",
        cval=-1e9,
    )
    peak_mask = (log_spec == local_max) & (log_spec > amp_threshold)
    freq_indices, time_indices = np.nonzero(peak_mask)

    if len(time_indices) == 0:
        return []

    duration_sec = max(samples.size / sample_rate, 0.5)
    max_peaks = int(duration_sec * MAX_PEAKS_PER_SECOND)

    if len(time_indices) > max_peaks:
        # Keep strongest peaks globally while preserving temporal spread
        amplitudes = log_spec[freq_indices, time_indices]
        top_idx = np.argpartition(amplitudes, -max_peaks)[-max_peaks:]
        freq_indices = freq_indices[top_idx]
        time_indices = time_indices[top_idx]

    # Sort strictly by time frame, then frequency bin
    order = np.lexsort((freq_indices, time_indices))
    return [(int(time_indices[i]), int(freq_indices[i])) for i in order]


def _pack_hash(f1: int, f2: int, dt: int) -> int:
    """Pack anchor freq bin, target freq bin, and time delta into a 31-bit integer."""
    return (f1 & 0x3FF) | ((f2 & 0x3FF) << 10) | ((dt & 0x1FF) << 20)


def generate_fingerprints(
    samples: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
) -> list[tuple[int, int]]:
    """
    Generate Shazam-style combinatorial landmark hashes from audio samples.
    Returns list of (hash_int, anchor_time_frame).
    """
    peaks = compute_spectrogram_peaks(samples, sample_rate=sample_rate)
    num_peaks = len(peaks)
    if num_peaks < 2:
        return []

    hashes: list[tuple[int, int]] = []
    for i in range(num_peaks):
        t1, f1 = peaks[i]
        paired = 0
        for j in range(i + 1, num_peaks):
            t2, f2 = peaks[j]
            dt = t2 - t1
            if dt < MIN_HASH_TIME_DELTA:
                continue
            if dt > MAX_HASH_TIME_DELTA:
                break
            if abs(f2 - f1) > MAX_FREQ_DELTA:
                continue
            hashes.append((_pack_hash(f1, f2, dt), t1))
            paired += 1
            if paired >= FAN_VALUE:
                break

    return hashes


def align_matches(
    query_hashes: list[tuple[int, int]],
    db_matches: list[tuple[int, int, int]],
    sample_rate: int = SAMPLE_RATE,
    top_k: int = 5,
) -> list[FingerprintMatch]:
    """
    Score candidate tracks by time-offset histogram coherence.
    db_matches contains tuples of (hash_int, track_id, db_offset_frame).
    """
    if not query_hashes or not db_matches:
        return []

    query_map: dict[int, list[int]] = defaultdict(list)
    for h, qt in query_hashes:
        # Limit duplicate identical query hashes to prevent noisy tones dominating
        if len(query_map[h]) < 6:
            query_map[h].append(qt)

    offset_hist: dict[int, Counter[int]] = defaultdict(Counter)
    track_totals: Counter[int] = Counter()

    for h, track_id, db_t in db_matches:
        q_times = query_map.get(h)
        if not q_times:
            continue
        for qt in q_times:
            # Quantize slightly? Keep exact frame and aggregate +/-1 window below.
            offset = db_t - qt
            offset_hist[track_id][offset] += 1
            track_totals[track_id] += 1

    if not offset_hist:
        return []

    q_count = len(query_hashes)
    # Normalization baseline scales smoothly with clip length
    expected_strong = max(min(q_count, 260) * 0.24, 24.0)

    results: list[FingerprintMatch] = []
    for track_id, counter in offset_hist.items():
        # Find best offset aggregating immediate +/- 1 frame neighbors for jitter tolerance
        best_offset = 0
        best_score = 0
        for off, count in counter.items():
            neighborhood = count + counter.get(off - 1, 0) + counter.get(off + 1, 0)
            if neighborhood > best_score:
                best_score = neighborhood
                best_offset = off

        total_hits = track_totals[track_id]
        coherence = best_score / max(total_hits, 1)

        # Confidence combines raw aligned hash count and temporal coherence
        raw_conf = best_score / expected_strong
        coherence_boost = 0.65 + 0.35 * min(coherence * 2.5, 1.0)
        confidence = min(0.99, round(raw_conf * coherence_boost, 3))

        offset_sec = max(0.0, round(best_offset * HOP_LENGTH / sample_rate, 1))
        results.append(
            FingerprintMatch(
                track_id=track_id,
                aligned_hashes=best_score,
                total_candidate_hashes=total_hits,
                offset_frames=best_offset,
                offset_sec=offset_sec,
                coherence=round(coherence, 3),
                confidence=confidence,
            )
        )

    results.sort(key=lambda m: (m.confidence, m.aligned_hashes), reverse=True)
    return results[:top_k]

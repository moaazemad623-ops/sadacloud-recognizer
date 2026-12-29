import subprocess
from pathlib import Path
import numpy as np

from .config import SAMPLE_RATE


class AudioDecodeError(RuntimeError):
    """Raised when ffmpeg cannot decode an input audio stream."""


def decode_audio_to_pcm(
    file_path: str | Path,
    sample_rate: int = SAMPLE_RATE,
    max_duration: float | None = None,
) -> np.ndarray:
    """Decode any audio/video file to mono float32 PCM samples using ffmpeg."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(file_path),
    ]
    if max_duration is not None and max_duration > 0:
        cmd.extend(["-t", str(max_duration)])
    cmd.extend(
        [
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "pipe:1",
        ]
    )

    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        stderr = proc.stderr.decode("utf-8", errors="ignore").strip()
        raise AudioDecodeError(stderr or "تعذر قراءة الملف الصوتي.")

    samples = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if samples.size == 0:
        raise AudioDecodeError("الملف الصوتي فارغ.")
    return samples


def convert_to_wav(
    input_path: str | Path,
    output_path: str | Path,
    max_duration: float = 18.0,
    sample_rate: int = 44100,
    start_sec: float = 0.0,
) -> Path:
    """Convert any browser-recorded or uploaded audio clip to clean 16-bit PCM WAV."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-nostdin",
        "-v",
        "error",
    ]
    if start_sec > 0:
        cmd.extend(["-ss", f"{start_sec:.2f}"])
    cmd.extend(
        [
            "-i",
            str(input_path),
            "-t",
            str(max_duration),
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-acodec",
            "pcm_s16le",
            str(out),
        ]
    )
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not out.exists() or out.stat().st_size == 0:
        stderr = proc.stderr.decode("utf-8", errors="ignore").strip()
        raise AudioDecodeError(stderr or "تعذر تجهيز المقطع الصوتي للتعرف.")
    return out


def get_audio_duration(file_path: str | Path) -> float:
    """Read duration in seconds using ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(file_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode == 0 and proc.stdout.strip():
        try:
            return max(0.0, float(proc.stdout.strip()))
        except ValueError:
            pass
    return 0.0

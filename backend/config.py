from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = DATA_DIR / "fingerprints.db"
FRONTEND_DIR = BASE_DIR / "frontend"

# Audio fingerprinting parameters (tuned for speed + phone-mic noise tolerance)
SAMPLE_RATE = 11025
FFT_WINDOW = 2048
HOP_LENGTH = 512

# Frequency band focus (Hz): captures melody, vocals, chords, and bass harmonics
MIN_FREQ_HZ = 80.0
MAX_FREQ_HZ = 4800.0

# 2D peak picking parameters (freq_bins, time_frames)
PEAK_NEIGHBORHOOD_FREQ = 16
PEAK_NEIGHBORHOOD_TIME = 12
MIN_PEAKS_PER_SECOND = 2
MAX_PEAKS_PER_SECOND = 38

# Combinatorial landmark hashing
FAN_VALUE = 12
MIN_HASH_TIME_DELTA = 1
MAX_HASH_TIME_DELTA = 75
MAX_FREQ_DELTA = 220

# Match acceptance thresholds
LOCAL_MATCH_MIN_ALIGNED = 12
LOCAL_MATCH_MIN_COHERENCE = 0.08
LOCAL_MATCH_MIN_CONFIDENCE = 0.22

# Shazam fallback settings
SHAZAM_CLIP_MAX_SEC = 18.0
SHAZAM_TIMEOUT_SEC = 22.0

# Indexing limits
DEFAULT_PLAYLIST_MAX_TRACKS = 15
MAX_UPLOAD_MB = 60

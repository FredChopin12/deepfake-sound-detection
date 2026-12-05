"""Audio loading and fixed-length helpers (used by S2 and S3)."""
import numpy as np
import soundfile as sf
import librosa


def load_audio(path, sample_rate):
    """Load a wav file as mono float32 at `sample_rate` Hz."""
    x, file_sr = sf.read(str(path), dtype="float32", always_2d=False)
    if x.ndim > 1:  # stereo -> mono (the dataset is mono, this is just a safety net)
        x = x.mean(axis=1)
    if file_sr != sample_rate:
        x = librosa.resample(x, orig_sr=file_sr, target_sr=sample_rate)
    return x.astype(np.float32)


def center_crop(x, n):
    """Keep the middle `n` samples. Shorter clips are returned unchanged."""
    if len(x) <= n:
        return x
    start = (len(x) - n) // 2
    return x[start:start + n]


def repeat_pad(x, n):
    """Make a short clip `n` samples long by repeating it.

    Repeating (instead of adding zeros) means the model cannot see
    "how much silence was added", which would leak the clip duration.
    """
    if len(x) >= n:
        return x[:n]
    if len(x) == 0:
        return np.zeros(n, dtype=np.float32)
    reps = int(np.ceil(n / len(x)))
    return np.tile(x, reps)[:n]


def fixed_length(x, n):
    """Centre-crop long clips and repeat-pad short ones to exactly `n` samples."""
    return repeat_pad(center_crop(x, n), n)

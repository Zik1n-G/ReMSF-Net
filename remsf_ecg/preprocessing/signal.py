"""Post-APG signal preprocessing: zero-state 50/60 Hz notch and z-score scaling."""
import numpy as np
from scipy.signal import iirnotch, lfilter

FS = 360
WIN = 3600
_B50, _A50 = iirnotch(50.0, 30.0, FS)
_B60, _A60 = iirnotch(60.0, 30.0, FS)


def apply_input(batch: np.ndarray) -> np.ndarray:
    """Demean, apply causal 50/60 Hz notch filters, and z-score each 10 s window."""
    arr = np.asarray(batch, dtype=np.float64)
    squeeze = arr.ndim == 1
    x = arr[None, :] if squeeze else arr
    if x.ndim != 2 or x.shape[1] != WIN:
        raise ValueError(f"Expected shape (N, {WIN}) or ({WIN},), got {arr.shape}")
    x = x - x.mean(axis=1, keepdims=True)
    x = lfilter(_B50, _A50, x, axis=1)
    x = lfilter(_B60, _A60, x, axis=1)
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True)
    out = ((x - mu) / (sd + 1e-6)).astype(np.float32)
    return out[0] if squeeze else out

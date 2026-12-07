"""Past-Only Background and Texture Features"""

import numpy as np
from scipy.ndimage import uniform_filter, sobel

from dataloader import load_rgb
from features import FEATURE_NAMES, extract_features

HISTORY_LAGS = (5, 15, 30, 60, 120)
TEMPORAL_FEATURE_NAMES = FEATURE_NAMES + [
    "background_delta_R", "background_delta_G", "background_delta_B",
    "normalized_background_delta_gray", "delta_gray_lag15", "delta_gray_lag60",
    "current_gray", "gradient_magnitude", "texture_std_5x5",
    "mean_background_delta_gray_5x5",
]

GRAY_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def extract_temporal_features(image, previous, history):
    """history contains RGB observations at HISTORY_LAGS, all before image.

    The reference approximates a rolling median using five past observations
    over 120 frames. This is not the median of every preceding frame. Current
    labels and ROI are never inputs. Short histories can repeat the first image.
    """
    
    if len(history) != len(HISTORY_LAGS) or any(h.shape != image.shape for h in history):
        raise ValueError("Expected five historical RGB images matching the current frame")
    base = extract_features(image, previous)
    past = np.stack(history).astype(np.float32)
    background = np.median(past, axis=0)
    gray = image @ GRAY_WEIGHTS
    background_gray = background @ GRAY_WEIGHTS
    past_gray = past @ GRAY_WEIGHTS
    # Robust estimate of typical temporal variation, with a noise floor.
    
    mad = np.median(np.abs(past_gray - np.median(past_gray, axis=0)), axis=0)
    residual = np.abs(gray - background_gray)
    normalized = np.minimum(residual / (1.4826 * mad + 0.02), 20)
    mean = uniform_filter(gray, size=5, mode="reflect")
    variance = uniform_filter(gray**2, size=5, mode="reflect") - mean**2
    gradient = np.hypot(sobel(gray, axis=0), sobel(gray, axis=1)) / 8
    
    extra = [
        normalized, np.abs(gray - past_gray[1]), np.abs(gray - past_gray[3]),
        gray, gradient, np.sqrt(np.maximum(variance, 0)),
        uniform_filter(residual, size=5, mode="reflect"),
    ]

    return np.concatenate(
        [base, np.abs(image - background), np.stack(extra, axis=-1)], axis=-1
    ).astype(np.float32)


def features_for_frame(sequence, sample):
    """Read historical RGB frames only; no fitting or annotation-based selection."""
    
    first = min(sequence.inputs)
    frame_id = sample["frame_id"]
    ids = [max(first, frame_id - lag) for lag in HISTORY_LAGS]
   
    if any(i >= frame_id for i in ids):
        raise ValueError("Historical frames must precede the current frame")
    history = [load_rgb(sequence.inputs[i]) for i in ids]

    return extract_temporal_features(sample["image"], sample["previous"], history)

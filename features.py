"""Six Hand-Crafted Pixel Feature Extractors"""

import numpy as np
from scipy.ndimage import uniform_filter


FEATURE_NAMES = [
    "abs_delta_R", "abs_delta_G", "abs_delta_B",
    "abs_delta_gray", "mean_delta_gray_5x5", "std_delta_gray_5x5",
]


def extract_features(image, previous):
    """RGB float arrays in [0, 1] -> H x W x 6 float32 features.

    Compare the current frame with the immediately preceding frame. The local
    mean and standard deviation summarize motion in a 5x5 neighbourhood.
    """

    if image.shape != previous.shape or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected matching H x W x 3 RGB images")

    # Cast before subtracting so uint8 inputs cannot silently wrap around.
    image, previous = image.astype(np.float32), previous.astype(np.float32)
    delta_rgb = np.abs(image - previous)
    weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    delta_gray = np.abs(image @ weights - previous @ weights)
    mean = uniform_filter(delta_gray, size=5, mode="reflect")
    variance = uniform_filter(delta_gray**2, size=5, mode="reflect") - mean**2
    std = np.sqrt(np.maximum(variance, 0))
    
    return np.concatenate(
        [delta_rgb, delta_gray[..., None], mean[..., None], std[..., None]], axis=-1
    ).astype(np.float32)


def predict_mask(model, image, previous):
    """Predict a full-resolution binary mask, without annotations or ROI."""
    
    features = extract_features(image, previous)
    prediction = model.predict(features.reshape(-1, len(FEATURE_NAMES)))
    
    return prediction.reshape(image.shape[:2]).astype(np.uint8)


def select_frames(sequence, count):
    """Evenly spaced eligible frames, selected without looking at their labels."""
    
    if count < 1:
        raise ValueError("Frame count must be positive")
    
    positions = np.linspace(0, len(sequence) - 1, min(count, len(sequence)), dtype=int)
    
    return [sequence.frame_ids[i] for i in positions]

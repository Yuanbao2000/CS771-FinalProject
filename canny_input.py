"""Canny preprocessing for the edge-only ACDC retrieval experiment."""

import cv2
import numpy as np
from PIL import Image


def canny_rgb(
    image: Image.Image,
    low_threshold: int = 100,
    high_threshold: int = 200,
) -> Image.Image:
    """Return a three-channel edge map at the input image's resolution."""
    if not 0 <= low_threshold < high_threshold:
        raise ValueError("Canny thresholds must satisfy 0 <= low < high")

    rgb = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    smoothed = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(smoothed, low_threshold, high_threshold)
    return Image.fromarray(edges).convert("RGB")

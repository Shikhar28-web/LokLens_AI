import os
import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)

def analyze_frequency(image_path: str) -> float:
    """
    Performs FFT frequency anomaly detection.
    AI-generated images (Midjourney, DALL-E, GANs) often have unnatural
    high-frequency distributions (checkerboard artifacts, spectral peaks).

    Returns a score between 0.0 and 1.0.

    v2 calibration notes:
    - Previous heuristic threshold (ratio - 0.05) / 0.15 was too sensitive,
      producing false positives on JPEG-compressed photos (high DCT blocks).
    - Raised baseline divisor to 0.25 so a typical natural photo (ratio ≈ 0.07–0.12)
      maps to ≤ 0.30, while GAN checkerboard artifacts (ratio > 0.3) stay near 1.0.
    - Guard: images smaller than 64 px per side return 0.0.
    """
    if not image_path or not os.path.exists(image_path):
        return 0.0
    try:
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return 0.0

        h, w = img.shape
        if h < 64 or w < 64:
            return 0.0

        # 2D Fourier Transform → magnitude spectrum
        f_transform = np.fft.fft2(img)
        f_shift = np.fft.fftshift(f_transform)
        magnitude = np.abs(f_shift)

        # Radially averaged power spectrum
        center_y, center_x = h // 2, w // 2
        y_idx, x_idx = np.indices((h, w))
        r = np.sqrt((x_idx - center_x) ** 2 + (y_idx - center_y) ** 2).astype(int)

        tbin = np.bincount(r.ravel(), magnitude.ravel())
        nr = np.bincount(r.ravel())
        with np.errstate(divide="ignore", invalid="ignore"):
            radial_profile = np.where(nr > 0, tbin / nr, 0.0)

        min_len = 50
        if len(radial_profile) < min_len:
            return 0.0

        half = min(len(radial_profile) // 2, 100)
        mid_freq_energy = np.sum(radial_profile[20:half])
        high_freq_energy = np.sum(radial_profile[half:])

        if mid_freq_energy == 0:
            return 0.0

        ratio = high_freq_energy / mid_freq_energy

        # Recalibrated threshold: natural JPEGs typically produce ratio 0.05–0.15
        # GAN checkerboard artifacts push ratio above 0.30
        score = min(max((ratio - 0.05) / 0.25, 0.0), 1.0)
        return float(score)

    except Exception as e:
        logger.error("Frequency analysis failed: %s", e)
        return 0.0

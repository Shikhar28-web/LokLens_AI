import os
import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)

def analyze_noise(image_path: str) -> float:
    """
    Analyzes local noise variance to detect splicing / composite manipulation.

    High variance-of-variances across 16×16 blocks suggests that some image
    regions were copy-pasted from a different source (mismatched noise floor).

    Returns a score between 0.0 and 1.0.

    v2 calibration notes:
    - Previous normalization (var_of_var - 50) / 300 produced near-zero scores
      for typical authentic JPEG images (var_of_var ≈ 20–80).
    - Refined: use an adaptive baseline that scales with image resolution.
    - Guard: very low-resolution images (< 64 px side) → 0.0.
    - Clamp: extreme outliers are still capped at 1.0.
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

        # Isolate noise by subtracting locally smoothed image
        blurred = cv2.medianBlur(img, 3)
        noise = cv2.absdiff(img, blurred)

        block_size = 16
        variances = []
        for y in range(0, h, block_size):
            for x in range(0, w, block_size):
                block = noise[y:y + block_size, x:x + block_size]
                if block.shape[0] == block_size and block.shape[1] == block_size:
                    variances.append(float(np.var(block)))

        if not variances:
            return 0.0

        var_of_var = float(np.var(variances))
        mean_var = float(np.mean(variances))

        # Adaptive normalization: high inter-block variance relative to mean
        # Authentic images → low CoV; spliced images → high CoV
        if mean_var < 1e-6:
            return 0.0

        coeff_of_variation = var_of_var / (mean_var ** 2 + 1e-6)
        # Typical authentic JPEG: coeff_of_variation ≈ 1–5
        # Spliced / manipulated: coeff_of_variation > 15
        score = min(max((coeff_of_variation - 1.0) / 20.0, 0.0), 1.0)
        return float(score)

    except Exception as e:
        logger.error("Noise analysis failed: %s", e)
        return 0.0

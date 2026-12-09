"""Describe visual texture and motion without identifying the scene."""

import cv2
import numpy as np
from PIL import Image

from prepare_clip_datasets import compute_temporal_feature_vector


_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


def face_forensics_features(frames: list[Image.Image]) -> np.ndarray:
    """Detect face-swap artifacts by comparing inner face texture/sharpness/noise to surrounding head/background."""
    face_cascade = cv2.CascadeClassifier(_CASCADE_PATH)
    ratios_sharp, ratios_noise, bright_diffs, contrast_ratios = [], [], [], []
    face_crops = []

    for frame in frames:
        gray_full = np.asarray(frame.convert("L"))
        fh_full, fw_full = gray_full.shape
        scale = min(1.0, 480.0 / max(fh_full, fw_full))
        if scale < 1.0:
            gray = cv2.resize(gray_full, (int(fw_full * scale), int(fh_full * scale)), interpolation=cv2.INTER_AREA)
        else:
            gray = gray_full
        h, w = gray.shape
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=4, minSize=(32, 32))
        if len(faces) == 0:
            continue
        x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
        face = cv2.resize(gray[y : y + fh, x : x + fw], (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

        pad_x, pad_y = int(fw * 0.35), int(fh * 0.35)
        rx1, ry1 = max(0, x - pad_x), max(0, y - pad_y)
        rx2, ry2 = min(w, x + fw + pad_x), min(h, y + fh + pad_y)
        ring = cv2.resize(gray[ry1:ry2, rx1:rx2], (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

        f_lap = float(cv2.Laplacian(face, cv2.CV_32F).var())
        r_lap = float(cv2.Laplacian(ring, cv2.CV_32F).var())
        f_noise = float(np.mean(np.abs(face - cv2.GaussianBlur(face, (0, 0), 0.85))))
        r_noise = float(np.mean(np.abs(ring - cv2.GaussianBlur(ring, (0, 0), 0.85))))

        ratios_sharp.append(f_lap / (r_lap + 1e-5))
        ratios_noise.append(f_noise / (r_noise + 1e-5))
        bright_diffs.append(abs(float(np.mean(face) - np.mean(ring))))
        contrast_ratios.append(float(np.std(face)) / (float(np.std(ring)) + 1e-5))
        face_crops.append(face)

    detected_ratio = len(face_crops) / max(len(frames), 1)
    if not face_crops:
        return np.zeros(11, dtype=np.float32)

    if len(face_crops) > 1:
        f_stack = np.stack(face_crops)
        f_temporal = np.mean(np.abs(np.diff(f_stack, axis=0)), axis=(1, 2))
        t_mean, t_std = float(np.mean(f_temporal)), float(np.std(f_temporal))
    else:
        t_mean, t_std = 0.0, 0.0

    return np.asarray([
        detected_ratio,
        float(np.mean(ratios_sharp)), float(np.std(ratios_sharp)),
        float(np.mean(ratios_noise)), float(np.std(ratios_noise)),
        float(np.mean(bright_diffs)), float(np.std(bright_diffs)),
        float(np.mean(contrast_ratios)), float(np.std(contrast_ratios)),
        t_mean, t_std,
    ], dtype=np.float32)


def multisource_features(frames: list[Image.Image], embeddings: np.ndarray) -> np.ndarray:
    """Retain appearance, motion, face-crop forensics, and changes in each half of a clip."""
    middle = len(embeddings) // 2
    first = compute_temporal_feature_vector(embeddings[:middle])
    last = compute_temporal_feature_vector(embeddings[middle:])
    return np.concatenate((
        compute_temporal_feature_vector(embeddings),
        last - first,
        authenticity_features(frames, embeddings),
        face_forensics_features(frames),
    )).astype(np.float32)


def _summarize(values: np.ndarray) -> np.ndarray:
    return np.concatenate((values.mean(axis=0), values.std(axis=0),
                           np.quantile(values, [0.1, 0.5, 0.9], axis=0).ravel()))


def authenticity_features(frames: list[Image.Image], frame_embeddings: np.ndarray) -> np.ndarray:
    """Pool texture, pixel motion, and CLIP frame changes into a fixed vector."""
    thumbnails = []
    for frame in frames:
        width, height = frame.size
        side = min(width, height)
        left, top = (width - side) // 2, (height - side) // 2
        crop = frame.crop((left, top, left + side, top + side)).convert("L")
        thumbnails.append(cv2.resize(np.asarray(crop), (128, 128), interpolation=cv2.INTER_AREA))
    pixels = np.asarray(thumbnails, dtype=np.float32) / 255.0
    coarse = np.stack([cv2.GaussianBlur(gray, (0, 0), 2.0) for gray in pixels])
    fine = np.stack([cv2.GaussianBlur(gray, (0, 0), 0.85) for gray in pixels])
    detail = pixels - fine
    medium = fine - coarse
    detail_energy = np.mean(np.abs(detail), axis=(1, 2))
    medium_energy = np.mean(np.abs(medium), axis=(1, 2))
    local_signal = np.abs(medium[:, 4:-4, 4:-4])
    local_noise = np.abs(detail[:, 4:-4, 4:-4])
    flat = local_signal <= np.quantile(local_signal, 0.4, axis=(1, 2), keepdims=True)
    flat_noise = np.sum(local_noise * flat, axis=(1, 2)) / np.maximum(flat.sum(axis=(1, 2)), 1)
    texture = np.column_stack((detail_energy, medium_energy, flat_noise,
                               detail_energy / (medium_energy + 1e-5),
                               flat_noise / (detail_energy + 1e-5)))

    coarse_change = np.mean(np.abs(np.diff(coarse, axis=0)), axis=(1, 2))
    detail_change = np.mean(np.abs(np.diff(detail, axis=0)), axis=(1, 2))
    strength_change = np.abs(np.diff(detail_energy)) / (detail_energy[1:] + detail_energy[:-1] + 1e-5)
    norm = np.linalg.norm(frame_embeddings, axis=1, keepdims=True)
    unit = frame_embeddings / np.maximum(norm, 1e-8)
    semantic_change = np.clip(1.0 - np.sum(unit[1:] * unit[:-1], axis=1), 0, 2)
    motion = np.column_stack((coarse_change, detail_change, strength_change, semantic_change,
                              detail_change / (coarse_change + 1e-5)))

    # Relative changes help distinguish jitter from deliberate camera or subject motion.
    typical = np.median(motion, axis=0)
    relative = motion / (typical + 1e-5)
    speed_change = np.abs(np.diff(motion, axis=0, prepend=motion[:1])) / (typical + 1e-5)
    span = 1.0 - np.clip(np.dot(unit[0], unit[-1]), -1, 1)
    return np.concatenate((
        _summarize(texture), _summarize(motion), _summarize(relative),
        _summarize(speed_change), [span, span / (semantic_change.sum() + 1e-5)],
    )).astype(np.float32)

"""
utils.py
--------
Small, dependency-light helper functions shared across the registry module
and the processing pipeline. Kept separate so both modules stay focused on
their own responsibilities (single-responsibility principle).
"""

import numpy as np
from datetime import datetime


def now_str() -> str:
    """Human-readable timestamp used for enrollment records and alerts."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def cosine_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Cosine distance between two embedding vectors.

    Cosine SIMILARITY measures the angle between two vectors, ranging from
    -1 (opposite) to 1 (identical direction). It is scale-invariant, which
    matters here because embeddings from slightly different lighting /
    exposure conditions can vary in magnitude even for the same face.

    Cosine DISTANCE = 1 - cosine_similarity, so:
        0.0  -> vectors point in exactly the same direction (identical face)
        1.0  -> vectors are orthogonal (unrelated faces)
        2.0  -> vectors point in opposite directions (never really happens
                with face embeddings, but mathematically possible)

    We use distance (not similarity) so that "smaller = more alike", which
    matches the intuitive meaning of a "threshold" in the same way as a
    physical distance in Euclidean space.
    """
    vec_a = np.asarray(vec_a, dtype=np.float64)
    vec_b = np.asarray(vec_b, dtype=np.float64)

    dot_product = np.dot(vec_a, vec_b)
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)

    if norm_a == 0 or norm_b == 0:
        # Degenerate embedding (should not happen with a healthy model,
        # but guarding against divide-by-zero keeps the app from crashing).
        return 1.0

    cosine_similarity = dot_product / (norm_a * norm_b)
    # Clip for numerical safety -- floating point error can push this
    # slightly outside [-1, 1], which would otherwise make the distance
    # value slightly nonsensical.
    cosine_similarity = np.clip(cosine_similarity, -1.0, 1.0)

    return float(1.0 - cosine_similarity)


def euclidean_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Straight-line ("as the crow flies") distance between two embedding
    vectors in 128-d / 512-d space. Unlike cosine distance, this metric
    IS sensitive to vector magnitude, so it is more sensitive to lighting
    / exposure differences between the enrollment photo and the live feed.
    Included here so the pipeline can offer either metric.
    """
    vec_a = np.asarray(vec_a, dtype=np.float64)
    vec_b = np.asarray(vec_b, dtype=np.float64)
    return float(np.linalg.norm(vec_a - vec_b))


def clamp_box(x: int, y: int, w: int, h: int, frame_width: int, frame_height: int):
    """Keep a bounding box fully inside the frame, guarding against faces
    detected right at the edge of the camera view (prevents OpenCV
    slicing errors when we crop the face region for embedding)."""
    x = max(0, x)
    y = max(0, y)
    w = min(w, frame_width - x)
    h = min(h, frame_height - y)
    return x, y, max(w, 1), max(h, 1)

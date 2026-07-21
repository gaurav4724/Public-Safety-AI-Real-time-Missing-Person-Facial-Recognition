"""
pipeline.py
-----------
Processing Pipeline (per architecture spec).

Responsibilities:
    1. Ingest frames from cv2.VideoCapture (done by the Streamlit frontend,
       which owns the camera object; this module just processes frames).
    2. Detect faces in every frame using a fast Haar Cascade detector so
       the video feed never feels laggy, even though the deep embedding
       model is much slower.
    3. Every Nth frame, extract a DeepFace embedding for each detected
       face and compare it (via cosine or Euclidean distance) against
       every enrolled embedding in the registry.
    4. Return draw-ready results: bounding boxes, colors, and labels.

--------------------------------------------------------------------------
THE MATH, EXPLAINED (for walking your professor through the logic):
--------------------------------------------------------------------------
Every enrolled face and every detected face is converted into a vector
(a list of floating point numbers) by the embedding model, e.g. Facenet512
outputs a 512-dimensional vector. Faces of the SAME person, even in
different photos/lighting/angles, tend to map to vectors that are close
together in this 512-dimensional space. Faces of DIFFERENT people map to
vectors that are far apart.

"Close" and "far" are quantified using a distance metric:

  - Cosine distance: measures the ANGLE between two vectors. 0 = identical
    direction (same identity), higher = more different identity. Robust to
    brightness/exposure differences.
  - Euclidean distance: straight-line distance between the two points in
    512-dimensional space. Also grows with vector magnitude, so it is a
    little more sensitive to lighting.

We pick a THRESHOLD (a maximum acceptable distance). For every detected
face in the live feed, we compute its distance to every enrolled face:

    distance(live_face_embedding, enrolled_embedding) < threshold
        -> MATCH (same identity, draw RED box + name)
    distance(live_face_embedding, enrolled_embedding) >= threshold for
    every enrolled person
        -> UNKNOWN (draw GREEN box, no name)

If there are multiple enrolled persons, we take the MINIMUM distance
across all of them (the closest / most likely match) and compare that
minimum against the threshold.

Threshold tuning is a real trade-off:
  - Too LOW  -> the system misses real matches (false negatives) because
               normal variation (angle, lighting) pushes distance above
               threshold.
  - Too HIGH -> the system falsely matches unrelated people (false
               positives), which is dangerous in a public-safety context.
Typical cosine-distance thresholds for Facenet512 sit around 0.30 - 0.40;
we expose this as a slider in the UI so it can be tuned live.
"""

import time
import cv2
import numpy as np

from deepface import DeepFace
from utils import cosine_distance, euclidean_distance, clamp_box, now_str

# Haar Cascade is a classical (non-deep-learning) face detector shipped
# with OpenCV. It is much faster than running DeepFace's own detector on
# every single frame, which is why we use it for the "live" bounding boxes
# and reserve the (slower, more accurate) DeepFace pipeline for the
# less-frequent embedding-extraction step.
_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


class FaceMatcher:
    """Stateful frame processor: detects faces every frame, but only runs
    the (expensive) embedding + matching step every `skip_n` frames,
    caching results for faces in between to keep the UI responsive."""

    def __init__(
        self,
        registry,
        model_name: str = "Facenet512",
        detector_backend: str = "opencv",
        distance_metric: str = "cosine",   # "cosine" or "euclidean"
        threshold: float = 0.35,
        skip_n: int = 3,
    ):
        self.registry = registry
        self.model_name = model_name
        self.detector_backend = detector_backend
        self.distance_metric = distance_metric
        self.threshold = threshold
        self.skip_n = max(1, skip_n)

        self._face_cascade = cv2.CascadeClassifier(_CASCADE_PATH)
        if self._face_cascade.empty():
            raise RuntimeError("OpenCV's Haar Cascade face detector could not be loaded.")
        self._frame_count = 0

        # Cache of the most recent match results, keyed by an approximate
        # face-position bucket, so that on "skip" frames we keep showing
        # the last known label instead of flickering back to "Unknown".
        self._last_labels = {}

    # ---------------------------------------------------------------- #
    def _distance(self, embedding_a: np.ndarray, embedding_b: np.ndarray) -> float:
        if self.distance_metric == "euclidean":
            return euclidean_distance(embedding_a, embedding_b)
        return cosine_distance(embedding_a, embedding_b)

    def _bucket_key(self, x, y, w, h):
        """Coarse spatial bucket so we can re-associate a face across
        frames without a full tracker -- good enough for a demo where
        faces move relatively slowly in front of a webcam."""
        return (x // 40, y // 40)

    # ---------------------------------------------------------------- #
    def detect_faces(self, frame_bgr: np.ndarray):
        """Fast, every-frame face detection using Haar Cascade.
        Returns a list of (x, y, w, h) bounding boxes in pixel coords."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)  # improves detection under uneven lighting

        try:
            faces = self._face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(60, 60),
            )
        except cv2.error:
            # Extremely defensive: a malformed frame should never crash
            # the live demo.
            faces = []

        return [tuple(map(int, f)) for f in faces]

    def _embed_face(self, face_crop_bgr: np.ndarray):
        """Run the (slow) deep embedding model on a single cropped face.
        Returns None if the embedding could not be computed."""
        try:
            reps = DeepFace.represent(
                img_path=face_crop_bgr,
                model_name=self.model_name,
                detector_backend="skip",  # we already cropped the face ourselves
                enforce_detection=False,
                align=True,
            )
            if not reps:
                return None
            return np.asarray(reps[0]["embedding"], dtype=np.float64)
        except Exception:
            # Model inference hiccup (e.g. face too blurry/out of frame
            # mid-crop) -- treat as "no embedding this frame" rather than
            # crashing the app.
            return None

    def _match_embedding(self, embedding: np.ndarray):
        """Compare one live embedding against every enrolled embedding.
        Returns (is_match: bool, name: str|None, contact: str|None,
        distance: float|None) using the closest enrolled identity."""
        _, names, contacts, embeddings = self.registry.get_embeddings_matrix()
        if not embeddings:
            return False, None, None, None

        candidates = [
            (name, contact, candidate_embedding)
            for name, contact, candidate_embedding in zip(names, contacts, embeddings)
            if candidate_embedding.shape == embedding.shape
        ]
        if not candidates:
            return False, None, None, None

        distances = [self._distance(embedding, candidate[2]) for candidate in candidates]
        best_idx = int(np.argmin(distances))
        best_name, best_contact, _ = candidates[best_idx]
        best_distance = distances[best_idx]

        if best_distance < self.threshold:
            return True, best_name, best_contact, best_distance
        return False, None, None, best_distance

    # ---------------------------------------------------------------- #
    def process_frame(self, frame_bgr: np.ndarray):
        """
        Main entry point called once per camera frame.

        Returns:
            annotated_frame (np.ndarray): frame with boxes/labels drawn
            events (list[dict]): any NEW matches found this frame, each
                                  like {"name":..., "contact":..., "distance":..., "time":...}
        """
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Received an empty camera frame.")

        self._frame_count += 1
        h_frame, w_frame = frame_bgr.shape[:2]
        events = []

        boxes = self.detect_faces(frame_bgr)
        run_embeddings_this_frame = (self._frame_count % self.skip_n == 0)

        for (x, y, w, h) in boxes:
            x, y, w, h = clamp_box(x, y, w, h, w_frame, h_frame)
            bucket = self._bucket_key(x, y, w, h)

            label = "Unknown"
            color = (0, 200, 0)  # GREEN (BGR) -- default, no match
            is_match = False

            if run_embeddings_this_frame:
                face_crop = frame_bgr[y:y + h, x:x + w]
                try:
                    embedding = self._embed_face(face_crop)
                except Exception:
                    embedding = None

                if embedding is not None:
                    is_match, name, contact, distance = self._match_embedding(embedding)
                    if is_match:
                        label = name
                        color = (0, 0, 255)  # RED (BGR) -- alert!
                        self._last_labels[bucket] = {
                            "label": name,
                            "color": color,
                            "contact": contact,
                            "distance": distance,
                            "expires_at_frame": self._frame_count + (self.skip_n * 10),
                        }
                        events.append({
                            "name": name,
                            "contact": contact,
                            "distance": round(float(distance), 4),
                            "time": now_str(),
                        })
                    else:
                        # Explicitly clear any stale cached match for this
                        # spot so a green box doesn't get stuck red.
                        self._last_labels.pop(bucket, None)
            else:
                # Skipped frame: reuse the last known label for this
                # screen position if it hasn't expired yet, so red boxes
                # don't flicker to green in between embedding cycles.
                cached = self._last_labels.get(bucket)
                if cached and cached["expires_at_frame"] >= self._frame_count:
                    label = cached["label"]
                    color = cached["color"]
                    is_match = True

            # ---- draw the bounding box + label -------------------------------
            cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), color, 2)
            text = label if is_match else "Unknown"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame_bgr, (x, y - th - 12), (x + tw + 8, y), color, -1)
            cv2.putText(
                frame_bgr, text, (x + 4, y - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA,
            )

        return frame_bgr, events

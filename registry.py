"""
registry.py
-----------
Registry Module (per architecture spec).

Responsibilities:
    1. Accept an uploaded photo of a missing person + metadata (name, alert
       contact number).
    2. Run that photo through DeepFace to obtain a fixed-length embedding
       vector (a numerical "fingerprint" of the face -- 128-d for models
       like FaceNet-128, up to 512-d for FaceNet512 / ArcFace).
    3. Persist enrollments to a local JSON file so the registry survives
       app restarts, without needing a real database for a classroom demo.

The JSON file is intentionally simple:

{
  "persons": [
    {
      "id": "b3f1...",
      "name": "Jane Doe",
      "contact": "+1-555-0100",
      "embedding": [0.0123, -0.0456, ...],
      "model_name": "Facenet512",
      "image_path": "data/faces/b3f1....jpg",
      "enrolled_at": "2026-07-20 14:05:11"
    },
    ...
  ]
}
"""

import os
import json
import uuid
import shutil
import numpy as np
from pathlib import Path

from deepface import DeepFace
from utils import now_str


class FaceRegistry:
    """Manages the local database of enrolled missing persons."""

    def __init__(
        self,
        db_path: str | None = None,
        faces_dir: str | None = None,
        model_name: str = "Facenet512",
        detector_backend: str = "opencv",
    ):
        project_dir = Path(__file__).resolve().parent
        self.db_path = Path(db_path) if db_path else project_dir / "data" / "registry.json"
        self.faces_dir = Path(faces_dir) if faces_dir else project_dir / "data" / "faces"
        self.model_name = model_name          # Which embedding model to use
        self.detector_backend = detector_backend  # Which face detector DeepFace uses internally

        self.faces_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        if not os.path.exists(self.db_path):
            self._save({"persons": []})

    # ---------------------------------------------------------------- #
    # Internal persistence helpers
    # ---------------------------------------------------------------- #
    def _load(self) -> dict:
        try:
            with open(self.db_path, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            # Corrupt or missing file -- fail safe with an empty registry
            # rather than crashing the whole Streamlit app.
            return {"persons": []}

    def _save(self, data: dict) -> None:
        temp_path = self.db_path.with_suffix(f"{self.db_path.suffix}.tmp")
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        temp_path.replace(self.db_path)

    # ---------------------------------------------------------------- #
    # Public API
    # ---------------------------------------------------------------- #
    def enroll(self, name: str, contact: str, source_image_path: str) -> dict:
        """
        Enroll a new missing person.

        source_image_path: path to the uploaded photo on disk (Streamlit's
        file_uploader gives us bytes, which the frontend writes to a temp
        file before calling this).

        Returns the newly created registry record, or raises a ValueError
        if no face could be detected in the uploaded photo (bad photo,
        wrong file type, etc.) so the frontend can show a friendly error.
        """
        person_id = uuid.uuid4().hex

        try:
            # DeepFace.represent() runs: detect face -> align -> pass
            # through the embedding model -> return a fixed-length vector.
            # enforce_detection=True means it raises if no face is found,
            # which we want here (we don't want to silently enroll a
            # blank/garbage embedding).
            embedding_objs = DeepFace.represent(
                img_path=source_image_path,
                model_name=self.model_name,
                detector_backend=self.detector_backend,
                enforce_detection=True,
                align=True,
            )
        except Exception as exc:
            raise ValueError(
                f"Could not detect a clear face in the uploaded photo: {exc}"
            )

        if not embedding_objs:
            raise ValueError("No face detected in the uploaded photo.")

        # If multiple faces are present, take the largest one (most likely
        # to be the primary subject of an enrollment photo).
        best = max(embedding_objs, key=lambda o: o.get("facial_area", {}).get("w", 0))
        embedding = best["embedding"]

        # Persist a copy of the source photo alongside the record so the
        # UI can display a thumbnail of who is enrolled.
        ext = os.path.splitext(source_image_path)[1] or ".jpg"
        stored_image_path = self.faces_dir / f"{person_id}{ext}"
        shutil.copy(source_image_path, stored_image_path)

        record = {
            "id": person_id,
            "name": name.strip(),
            "contact": contact.strip(),
            "embedding": embedding,
            "model_name": self.model_name,
            "image_path": str(stored_image_path),
            "enrolled_at": now_str(),
        }

        data = self._load()
        data["persons"].append(record)
        self._save(data)
        return record

    def list_all(self) -> list:
        """Return every enrolled person (without recomputing anything)."""
        return self._load().get("persons", [])

    def delete(self, person_id: str) -> None:
        """Remove a person from the registry (and their stored photo)."""
        data = self._load()
        remaining = []
        for p in data.get("persons", []):
            if p["id"] == person_id:
                # Best-effort cleanup of the stored image file.
                try:
                    image_path = Path(p["image_path"])
                    if image_path.exists():
                        image_path.unlink()
                except OSError:
                    pass
            else:
                remaining.append(p)
        data["persons"] = remaining
        self._save(data)

    def get_embeddings_matrix(self):
        """
        Convenience accessor for the pipeline: returns parallel lists of
        (ids, names, contacts, embeddings) so the matcher doesn't need to
        know anything about the JSON schema.
        """
        persons = self.list_all()
        ids = [p["id"] for p in persons]
        names = [p["name"] for p in persons]
        contacts = [p["contact"] for p in persons]
        embeddings = [np.asarray(p["embedding"], dtype=np.float64) for p in persons]
        return ids, names, contacts, embeddings

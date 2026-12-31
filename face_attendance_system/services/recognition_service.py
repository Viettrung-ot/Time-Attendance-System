import json
import logging

import numpy as np
from pathlib import Path
from tflite_runtime.interpreter import Interpreter

from config import (
    MOBILEFACENET_MODEL_PATH,
    FACE_CROP_SIZE,
    EMBEDDINGS_PATH,
    RECOGNITION_THRESHOLD,
    RECOGNITION_TOP_K,
    FACE_ALIGNMENT_ENABLED,
)

logger = logging.getLogger(__name__)


def l2_normalize_rows(matrix):
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix[np.newaxis, :]
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def score_templates(query_embedding, templates, top_k):
    """Mean of the top-k cosine similarities between a query and templates."""
    similarities = templates @ query_embedding
    k = max(1, min(top_k, similarities.shape[0]))
    top = np.partition(similarities, -k)[-k:]
    return float(np.mean(top))


def select_mode(data, aligned):
    """Drop people whose templates were built in the other alignment mode.

    Scores between aligned and unaligned faces are meaningless, so those
    people stay unknown (fail closed) until the templates are rebuilt.
    """
    usable = {}
    for person_id, item in data.items():
        if bool(item.get("aligned", False)) == bool(aligned):
            usable[person_id] = item
        else:
            logger.error(
                "Templates of %s were built with alignment %s but it is now %s; "
                "ignored. Run tools/build_embeddings.py",
                person_id,
                "on" if item.get("aligned", False) else "off",
                "on" if aligned else "off",
            )
    return usable


def parse_embeddings_database(data):
    """Return {person_id: (n, d) normalized template matrix}.

    Supports the multi-template format ("embeddings": [[...], ...]) and the
    legacy single-vector format ("embedding": [...]).
    """
    known_embeddings = {}

    for person_id, item in data.items():
        templates = item.get("embeddings") or [item["embedding"]]
        known_embeddings[person_id] = l2_normalize_rows(templates)

    return known_embeddings


class MobileFaceNetRecognizer:
    def __init__(
        self,
        model_path=MOBILEFACENET_MODEL_PATH,
        input_size=FACE_CROP_SIZE,
        embeddings_path=EMBEDDINGS_PATH,
        threshold=RECOGNITION_THRESHOLD,
        top_k=RECOGNITION_TOP_K,
        aligned=FACE_ALIGNMENT_ENABLED,
     ):
        self.aligned = aligned
        self.model_path = str(model_path)
        self.input_size = input_size
        self.embeddings_path = Path(embeddings_path)
        self.threshold = threshold
        self.top_k = top_k

        self.interpreter = Interpreter(model_path=self.model_path)
        self.interpreter.allocate_tensors()

        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        self.input_index = self.input_details[0]["index"]
        self.output_index = self.output_details[0]["index"]

        self.known_embeddings = self.load_embeddings()

    def load_embeddings(self):
        if not self.embeddings_path.is_file():
            return {}

        with self.embeddings_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        return parse_embeddings_database(select_mode(data, self.aligned))

    def identify(self, face_rgb):
        if not self.known_embeddings:
            return {
                "person_id": "unknown",
                "similarity": 0.0,
                "matched": False,
            }

        query_embedding = self.get_embedding(face_rgb)

        best_person_id = "unknown"
        best_similarity = -1.0

        for person_id, templates in self.known_embeddings.items():
            similarity = score_templates(query_embedding, templates, self.top_k)

            if similarity > best_similarity:
                best_similarity = similarity
                best_person_id = person_id

        matched = best_similarity >= self.threshold

        if not matched:
            best_person_id = "unknown"

        return {
            "person_id": best_person_id,
            "similarity": best_similarity,
            "matched": matched,
        }

    def preprocess(self, face_rgb):
        face = face_rgb.astype(np.float32)
        face = (face - 127.5) / 128.0
        face = np.expand_dims(face, axis=0)
        return face

    def get_embedding(self, face_rgb):
        input_tensor = self.preprocess(face_rgb)

        self.interpreter.set_tensor(self.input_index, input_tensor)
        self.interpreter.invoke()

        embedding = self.interpreter.get_tensor(self.output_index)[0]
        embedding = self.l2_normalize(embedding)
        
        return embedding

    def l2_normalize(self, vector):
        norm = np.linalg.norm(vector)

        if norm == 0:
            return vector

        return vector / norm

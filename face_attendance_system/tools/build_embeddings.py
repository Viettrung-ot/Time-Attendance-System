"""Build the multi-template face embedding database from datasets/faces.

For every person directory:
  1. Reject images failing the quality gate (utils/face_quality.py:
     frontal pose with both eyes visible, sharpness, brightness), then
     compute one embedding per remaining image.
  2. Iteratively drop the worst image while its leave-one-out similarity to
     the mean of the remaining images is below ENROLL_MIN_SIMILARITY
     (extreme pose, blur, closed eyes, bad lighting...). Images are never
     deleted from disk, only excluded from the templates.
  3. Store every accepted embedding as a template, plus the mean embedding
     for backward compatibility.
  4. Print a leave-one-out report using the same top-k scoring as runtime.

Usage:
  ./.venv/bin/python tools/build_embeddings.py [--dry-run] [--skip-quality]
      [--min-similarity 0.65] [--min-images 5]
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    DATASET_DIR,
    EMBEDDINGS_PATH,
    ENROLL_MIN_SIMILARITY,
    RECOGNITION_THRESHOLD,
    RECOGNITION_TOP_K,
)
from services.recognition_service import (
    MobileFaceNetRecognizer,
    l2_normalize_rows,
    score_templates,
)
from utils.face_quality import assess_face_quality


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-similarity", type=float, default=ENROLL_MIN_SIMILARITY)
    parser.add_argument(
        "--min-images",
        type=int,
        default=5,
        help="Never drop below this many templates; warn if fewer are available",
    )
    parser.add_argument(
        "--skip-quality",
        action="store_true",
        help="Do not apply the pose/blur/brightness quality gate",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print the report, do not write the embeddings file",
    )
    return parser.parse_args()


def load_face_rgb(image_path):
    image_bgr = cv2.imread(str(image_path))

    if image_bgr is None:
        return None

    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def mean_direction(embeddings):
    return l2_normalize_rows(np.mean(embeddings, axis=0))[0]


def leave_one_out_similarities(embeddings):
    """Similarity of each embedding to the mean of all the others."""
    total = embeddings.sum(axis=0)
    similarities = []

    for index in range(len(embeddings)):
        others_mean = l2_normalize_rows(total - embeddings[index])[0]
        similarities.append(float(embeddings[index] @ others_mean))

    return np.array(similarities)


def select_templates(embeddings, min_similarity, min_images):
    """Return (accepted_indices, rejected [(index, similarity)])."""
    accepted = list(range(len(embeddings)))
    rejected = []

    while len(accepted) > min_images:
        similarities = leave_one_out_similarities(embeddings[accepted])
        worst = int(np.argmin(similarities))

        if similarities[worst] >= min_similarity:
            break

        rejected.append((accepted[worst], float(similarities[worst])))
        del accepted[worst]

    return accepted, rejected


def leave_one_out_scores(templates, top_k):
    """Runtime score of each template against all the other templates."""
    scores = []

    for index in range(len(templates)):
        others = np.delete(templates, index, axis=0)
        scores.append(score_templates(templates[index], others, top_k))

    return np.array(scores)


def describe(values):
    return (
        f"min {values.min():.3f}  p10 {np.percentile(values, 10):.3f}  "
        f"mean {values.mean():.3f}  max {values.max():.3f}"
    )


def build_person(person_dir, recognizer, args):
    image_paths = []
    embeddings = []
    quality_rejected = []
    total_images = 0

    for image_path in sorted(person_dir.glob("*.jpg")):
        total_images += 1
        face_rgb = load_face_rgb(image_path)

        if face_rgb is None:
            quality_rejected.append((image_path.name, ["unreadable"]))
            continue

        if not args.skip_quality:
            quality = assess_face_quality(face_rgb)
            if not quality.ok:
                quality_rejected.append((image_path.name, quality.reasons))
                continue

        image_paths.append(image_path)
        embeddings.append(recognizer.get_embedding(face_rgb))

    print(f"  images: {total_images}  passed quality gate: {len(embeddings)}")
    for name, reasons in quality_rejected:
        print(f"    quality rejected {name}  {','.join(reasons)}")

    if not embeddings:
        return None

    embeddings = l2_normalize_rows(embeddings)
    accepted, rejected = select_templates(
        embeddings,
        args.min_similarity,
        args.min_images,
    )
    templates = embeddings[accepted]

    print(f"  consensus accepted: {len(accepted)}  rejected: {len(rejected)}")
    for index, similarity in sorted(rejected, key=lambda item: item[1]):
        print(f"    consensus rejected {image_paths[index].name}  loo_similarity {similarity:.3f}")

    if len(templates) < args.min_images:
        print(
            f"  WARNING: only {len(templates)} templates (< {args.min_images}). "
            "Re-collect frontal, well-lit images with tools/collect_faces.py"
        )

    if len(templates) >= 2:
        scores = leave_one_out_scores(templates, RECOGNITION_TOP_K)
        below = int(np.sum(scores < RECOGNITION_THRESHOLD))
        print(f"  leave-one-out top-{RECOGNITION_TOP_K} score: {describe(scores)}")
        print(f"  below threshold {RECOGNITION_THRESHOLD}: {below}/{len(scores)}")

    return {
        "person_id": person_dir.name,
        "embedding": mean_direction(templates).tolist(),
        "embeddings": templates.tolist(),
        "source_images": [image_paths[index].name for index in accepted],
        "rejected_images": (
            [name for name, _ in quality_rejected]
            + [image_paths[index].name for index, _ in rejected]
        ),
    }


def write_database(database):
    EMBEDDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)

    if EMBEDDINGS_PATH.is_file() and EMBEDDINGS_PATH.stat().st_size > 0:
        backup_path = EMBEDDINGS_PATH.with_name(
            f"{EMBEDDINGS_PATH.name}.bak_{time.strftime('%Y%m%d_%H%M%S')}"
        )
        shutil.copy2(EMBEDDINGS_PATH, backup_path)
        print(f"Backup: {backup_path}")

    temp_path = EMBEDDINGS_PATH.with_suffix(".json.tmp")
    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(database, file, indent=2)
    temp_path.replace(EMBEDDINGS_PATH)

    print(f"Saved embeddings to: {EMBEDDINGS_PATH}")


def iter_person_dirs(dataset_dir):
    """Person directories only; names starting with "_" or "." are archives
    (e.g. datasets/faces/_archive) and are never enrolled."""
    return sorted(
        path
        for path in Path(dataset_dir).iterdir()
        if path.is_dir() and not path.name.startswith(("_", "."))
    )


def main():
    args = parse_args()
    recognizer = MobileFaceNetRecognizer()
    database = {}

    for person_dir in iter_person_dirs(DATASET_DIR):
        print(f"Building templates for: {person_dir.name}")
        entry = build_person(person_dir, recognizer, args)

        if entry is None:
            print(f"  no valid images for: {person_dir.name}")
            continue

        database[person_dir.name] = entry

    print(f"Total people: {len(database)}")

    if args.dry_run:
        print("Dry run: embeddings file not written")
        return

    write_database(database)


if __name__ == "__main__":
    main()

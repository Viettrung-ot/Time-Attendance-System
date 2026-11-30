import unittest

import numpy as np

from services.recognition_service import (
    l2_normalize_rows,
    parse_embeddings_database,
    score_templates,
)
import tempfile
from pathlib import Path

from tools.build_embeddings import iter_person_dirs, select_templates


class IterPersonDirsTests(unittest.TestCase):
    def test_archive_and_hidden_dirs_are_skipped(self):
        with tempfile.TemporaryDirectory() as root:
            for name in ["trung", "an", "_archive", ".cache"]:
                (Path(root) / name).mkdir()
            (Path(root) / "note.txt").write_text("x")
            names = [path.name for path in iter_person_dirs(root)]
        self.assertEqual(names, ["an", "trung"])


class ScoreTemplatesTests(unittest.TestCase):
    def test_mean_of_top_k_similarities(self):
        templates = l2_normalize_rows(np.eye(4))
        query = l2_normalize_rows([1.0, 1.0, 0.0, 0.0])[0]
        # similarities: 0.707, 0.707, 0, 0
        self.assertAlmostEqual(score_templates(query, templates, 2), 0.7071, places=4)
        self.assertAlmostEqual(score_templates(query, templates, 4), 0.3536, places=4)

    def test_top_k_larger_than_template_count(self):
        templates = l2_normalize_rows([[1.0, 0.0]])
        query = np.array([1.0, 0.0], dtype=np.float32)
        self.assertAlmostEqual(score_templates(query, templates, 3), 1.0, places=6)


class ParseEmbeddingsDatabaseTests(unittest.TestCase):
    def test_multi_template_format(self):
        data = {"a": {"embedding": [1, 0], "embeddings": [[2, 0], [0, 3]]}}
        templates = parse_embeddings_database(data)["a"]
        np.testing.assert_allclose(templates, [[1, 0], [0, 1]])

    def test_legacy_single_embedding_format(self):
        data = {"a": {"embedding": [3, 4]}}
        templates = parse_embeddings_database(data)["a"]
        self.assertEqual(templates.shape, (1, 2))
        np.testing.assert_allclose(templates, [[0.6, 0.8]])


class SelectTemplatesTests(unittest.TestCase):
    def test_outlier_is_rejected_and_min_images_respected(self):
        rng = np.random.default_rng(0)
        center = l2_normalize_rows(rng.normal(size=16))[0]
        inliers = l2_normalize_rows(center + 0.05 * rng.normal(size=(6, 16)))
        outlier = l2_normalize_rows(rng.normal(size=16))
        embeddings = np.vstack([inliers, outlier])

        accepted, rejected = select_templates(embeddings, 0.8, min_images=3)
        self.assertEqual([index for index, _ in rejected], [6])
        self.assertEqual(accepted, list(range(6)))

        accepted, rejected = select_templates(embeddings, 1.01, min_images=3)
        self.assertEqual(len(accepted), 3)


if __name__ == "__main__":
    unittest.main()

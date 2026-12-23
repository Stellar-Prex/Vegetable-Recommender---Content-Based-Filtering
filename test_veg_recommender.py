"""Unit tests for the Nutrient-Specific Vegetable Recommendation System."""

import unittest

import numpy as np

from veg_recommender import (
    HOLISTIC_FEATURES,
    MACRO_FEATURES,
    MICRO_FEATURES,
    VegetableRecommender,
    load_and_preprocess,
    recommend_vegetables_based_on_liking,
)


class TestVegetableRecommender(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_and_preprocess("vegetables.csv")
        cls.recommender = VegetableRecommender(cls.df)

    def test_preprocessing_types_and_nulls(self) -> None:
        self.assertEqual(self.df.isna().sum().sum(), 0)
        for col in HOLISTIC_FEATURES:
            self.assertEqual(self.df[col].dtype, np.float64)
        self.assertEqual(len(MACRO_FEATURES), 7)
        self.assertEqual(len(MICRO_FEATURES), 14)
        self.assertEqual(len(HOLISTIC_FEATURES), 21)

    def test_similarity_matrices_properties(self) -> None:
        for engine in ("macro", "micro", "holistic"):
            mat = self.recommender.similarity_matrices[engine].to_numpy()
            self.assertTrue(np.allclose(mat, mat.T, atol=1e-7))
            self.assertTrue(np.allclose(np.diag(mat), 1.0, atol=1e-7))
            self.assertTrue(np.all((mat >= -1.0 - 1e-7) & (mat <= 1.0 + 1e-7)))

    def test_recommendations_exclude_self_and_sorted(self) -> None:
        res = recommend_vegetables_based_on_liking(
            self.recommender, "Tomatoes, red, ripe, raw", engine="micro", top_n=5
        )
        self.assertEqual(len(res), 5)
        self.assertNotIn("Tomatoes, red, ripe, raw", res["vegetable"].tolist())
        scores = res["similarity_score"].tolist()
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_missing_item_handled_gracefully(self) -> None:
        partial = recommend_vegetables_based_on_liking(self.recommender, "Peppers")
        self.assertIsInstance(partial, str)
        self.assertIn("Did you mean", partial)

        missing = recommend_vegetables_based_on_liking(self.recommender, "Dragonfruit")
        self.assertIsInstance(missing, str)
        self.assertIn("not found", missing)


if __name__ == "__main__":
    unittest.main()

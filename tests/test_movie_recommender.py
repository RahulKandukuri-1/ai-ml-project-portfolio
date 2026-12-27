import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1] / "01_movie_recommender"
sys.path.insert(0, str(PROJECT))
import recommend  # noqa: E402


class MovieRecommenderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        data = Path(self.temp.name)
        pd.DataFrame([
            {"movieId": 1, "title": "Toy Story (1995)", "genres": "Adventure|Animation|Children|Comedy"},
            {"movieId": 2, "title": "Jumanji (1995)", "genres": "Adventure|Children|Fantasy"},
            {"movieId": 3, "title": "Grumpier Old Men (1995)", "genres": "Comedy|Romance"},
            {"movieId": 4, "title": "Waiting to Exhale (1995)", "genres": "Comedy|Drama|Romance"},
            {"movieId": 5, "title": "Father of the Bride Part II (1995)", "genres": "Comedy"},
        ]).to_csv(data / "movies.csv", index=False)
        pd.DataFrame([
            {"userId": 1, "movieId": 1, "rating": 5, "timestamp": 1},
            {"userId": 1, "movieId": 2, "rating": 4, "timestamp": 2},
            {"userId": 1, "movieId": 3, "rating": 2, "timestamp": 3},
            {"userId": 2, "movieId": 1, "rating": 4, "timestamp": 1},
            {"userId": 2, "movieId": 2, "rating": 5, "timestamp": 2},
            {"userId": 2, "movieId": 4, "rating": 3, "timestamp": 3},
            {"userId": 3, "movieId": 1, "rating": 5, "timestamp": 1},
            {"userId": 3, "movieId": 5, "rating": 4, "timestamp": 2},
            {"userId": 3, "movieId": 3, "rating": 1, "timestamp": 3},
            {"userId": 4, "movieId": 2, "rating": 4, "timestamp": 1},
            {"userId": 4, "movieId": 5, "rating": 5, "timestamp": 2},
            {"userId": 4, "movieId": 4, "rating": 3, "timestamp": 3},
        ]).to_csv(data / "ratings.csv", index=False)
        self.old_data = recommend.DATA
        recommend.DATA = data

    def tearDown(self):
        recommend.DATA = self.old_data
        self.temp.cleanup()

    def test_all_recommendation_modes_return_valid_results(self):
        for method in ("content", "collaborative", "hybrid"):
            with self.subTest(method=method):
                result = recommend.recommend("Toy Story", top_n=3, method=method)
                self.assertEqual(len(result), 3)
                self.assertIn("title", result.columns)
                self.assertIn("score", result.columns)
                self.assertNotIn("Toy Story (1995)", result["title"].tolist())
                self.assertTrue(result["score"].notna().all())

    def test_unknown_title_fails_with_clear_error(self):
        movies, _ = recommend.load_data()
        with self.assertRaises(ValueError):
            recommend.match_movie("This Movie Does Not Exist", movies)


if __name__ == "__main__":
    unittest.main()

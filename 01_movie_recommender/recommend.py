import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from rapidfuzz import process, fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE = Path(__file__).parent
DATA = BASE / "data" / "ml-latest-small"

def load_data():
    movies = pd.read_csv(DATA / "movies.csv")
    ratings = pd.read_csv(DATA / "ratings.csv")
    movies["genres"] = movies["genres"].fillna("").str.replace("|", " ", regex=False)
    return movies, ratings

def build_content_model(movies):
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(movies["genres"])
    return cosine_similarity(matrix), vectorizer

def build_user_similarity(ratings):
    matrix = ratings.pivot_table(index="userId", columns="movieId", values="rating").fillna(0)
    sim = cosine_similarity(matrix)
    return matrix, pd.DataFrame(sim, index=matrix.index, columns=matrix.index)

def match_movie(title, movies):
    choices = movies["title"].tolist()
    match = process.extractOne(title, choices, scorer=fuzz.WRatio)
    if not match or match[1] < 45:
        raise ValueError(f"No close movie title found for {title!r}. Try a more exact title.")
    print(f"Matched title: {match[0]} (match score: {match[1]:.0f})")
    return int(movies.loc[movies["title"] == match[0], "movieId"].iloc[0])

def recommend(title, top_n=10, method="hybrid"):
    movies, ratings = load_data()
    content_sim, _ = build_content_model(movies)
    movie_id = match_movie(title, movies)
    idx = movies.index[movies["movieId"] == movie_id][0]
    content_scores = content_sim[idx]

    # Aggregate ratings from users who liked the selected movie.
    matrix, user_sim = build_user_similarity(ratings)
    users = matrix.index[matrix[movie_id] > 0] if movie_id in matrix.columns else []
    collaborative = pd.Series(0.0, index=movies["movieId"])
    if len(users):
        liked_users = []
        for uid in users:
            if matrix.loc[uid, movie_id] >= 4:
                liked_users.append(uid)
        if liked_users:
            weights = user_sim.loc[liked_users].mean(axis=0)
            user_scores = matrix.mul(weights, axis=0).sum(axis=0) / (weights.sum() + 1e-9)
            collaborative.update(user_scores)

    content = pd.Series(content_scores, index=movies["movieId"])
    content.loc[movie_id] = -1
    collaborative.loc[movie_id] = -1

    def norm(s):
        s = s.astype(float)
        lo, hi = s.min(), s.max()
        return (s - lo) / (hi - lo + 1e-9)

    if method == "content":
        score = norm(content)
    elif method == "collaborative":
        score = norm(collaborative)
    else:
        score = 0.55 * norm(content) + 0.45 * norm(collaborative)

    result = movies.set_index("movieId").join(score.rename("score")).sort_values("score", ascending=False)
    return result.head(top_n)[["title", "genres", "score"]].reset_index(drop=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--movie", required=True, help="Movie title, e.g. Toy Story (1995)")
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--method", choices=["hybrid", "content", "collaborative"], default="hybrid")
    args = parser.parse_args()
    if not (DATA / "movies.csv").exists():
        raise SystemExit("Dataset missing. Run: python download_data.py")
    print(recommend(args.movie, args.top, args.method).to_string(index=False))

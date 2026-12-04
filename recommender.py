"""Hybrid movie recommender: users' shared likes + genre similarity."""
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

GENRES = ["unknown", "Action", "Adventure", "Animation", "Children", "Comedy", "Crime",
          "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery",
          "Romance", "Sci-Fi", "Thriller", "War", "Western"]


def load_data(ratings_path="u.data", movies_path="u.item"):
    ratings = pd.read_csv(ratings_path, sep="\t", names=["user_id", "movie_id", "rating", "timestamp"])
    cols = ["movie_id", "title", "release_date", "video_release", "imdb_url"] + GENRES
    movies = pd.read_csv(movies_path, sep="|", encoding="latin-1", names=cols)
    movies = movies[movies["title"] != "unknown"]

    # The dataset lists some films twice under different ids: merge them
    first_id = movies.groupby("title")["movie_id"].transform("first")
    ratings["movie_id"] = ratings["movie_id"].replace(dict(zip(movies["movie_id"], first_id)))
    movies = movies.drop_duplicates("title").set_index("movie_id")
    ratings = ratings[ratings["movie_id"].isin(movies.index)]
    ratings = ratings.drop_duplicates(["user_id", "movie_id"])
    return ratings, movies


def build_model(ratings, movies, shrink=20, genre_weight=0.1, popularity_power=0.25):
    liked = ratings[ratings["rating"] >= 4]
    matrix = pd.crosstab(liked["user_id"], liked["movie_id"]).reindex(columns=movies.index, fill_value=0)
    values = matrix.to_numpy(dtype=float)
    together = values.T @ values  # users who liked both films
    likes = values.sum(axis=0)
    # Shared likes, adjusted so that blockbusters do not dominate every list
    norm = np.outer(likes ** (1 - popularity_power), likes ** popularity_power)
    collab = together / np.maximum(norm, 1) * together / (together + shrink)  # trust larger overlaps more
    collab /= np.maximum(collab.max(axis=1, keepdims=True), 1e-9)
    content = cosine_similarity(movies[GENRES].to_numpy())
    score = (1 - genre_weight) * collab + genre_weight * content
    score += 1e-6 * likes / max(likes.max(), 1)  # break ties by popularity
    np.fill_diagonal(score, -np.inf)
    return {"score": score, "together": together, "likes": likes}


def recommend(model, movies, movie_id, n=10):
    row = movies.index.get_loc(movie_id)
    top = np.argsort(model["score"][row])[::-1][:n]
    results = []
    for j in top:
        info = movies.iloc[j]
        results.append({
            "Title": info["title"],
            "Genres": ", ".join(g for g in GENRES if info[g] == 1),
            "Liked both": int(model["together"][row, j]),
            "Score": round(float(model["score"][row, j]), 3),
        })
    return pd.DataFrame(results, index=range(1, len(results) + 1))

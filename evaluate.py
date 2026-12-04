"""Hit rate@10: from one liked film, does the top 10 contain another film the user liked later?"""
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from recommender import GENRES, build_model, load_data

ratings, movies = load_data()


def split(data):
    data = data.sort_values(["user_id", "timestamp"], kind="stable")
    position = data.groupby("user_id").cumcount() / data.groupby("user_id")["user_id"].transform("size")
    return data[position < 0.8], data[position >= 0.8]


def original_scores(train):
    pivot = train.pivot_table(index="user_id", columns="movie_id", values="rating").reindex(columns=movies.index)
    corr = pivot.corr(min_periods=50).fillna(0).to_numpy()
    score = 0.7 * corr + 0.3 * cosine_similarity(movies[GENRES].to_numpy())
    np.fill_diagonal(score, -np.inf)
    return score


def hit_rate(score, train, test, seeds=5):
    rng = np.random.default_rng(0)
    hits = []
    for user, seen in train.groupby("user_id"):
        liked = seen.loc[seen["rating"] >= 4, "movie_id"].to_numpy()
        target = test.loc[(test["user_id"] == user) & (test["rating"] >= 4), "movie_id"]
        if len(liked) == 0 or len(target) == 0:
            continue
        seen_rows = movies.index.get_indexer(seen["movie_id"])
        target_rows = set(movies.index.get_indexer(target))
        for seed in rng.choice(liked, min(seeds, len(liked)), replace=False):
            s = score[movies.index.get_loc(seed)].copy()
            s[seen_rows] = -np.inf
            hits.append(bool(target_rows & set(np.argsort(s)[::-1][:10])))
    return np.mean(hits), len(hits)


train, test = split(ratings)
fit, valid = split(train)
if __name__ == "__main__":
    popular = train[train["rating"] >= 4]["movie_id"].value_counts().reindex(movies.index, fill_value=0).to_numpy(float)
    print("TEST original", hit_rate(original_scores(train), train, test))
    print("TEST popular", hit_rate(np.tile(popular, (len(movies), 1)), train, test))
    print("TEST new", hit_rate(build_model(train, movies)["score"], train, test))
    style = build_model(train, movies, genre_weight=0.3, popularity_power=0.5)
    print("TEST similar style", hit_rate(style["score"], train, test))

# 🎬 Hybrid Movie Recommender

Pick a movie you liked and get recommendations, using the MovieLens 100K dataset.

🔗 **Live Demo:** [Vercel](https://movie-recommender-lake-omega.vercel.app/) · [Streamlit](https://movierecommender-g3cn6x3n25enp3ker6byc5.streamlit.app/)

## ✨ Features
- **Similar style:** gives more weight to genre and niche matches
- **Fans also liked:** leans towards popular films that fans also rated highly
- Shows genres and how many users liked both films
- Warns when a film has too little data

## 🧠 How It Works
1. A rating of 4 or 5 counts as a "like"
2. Films are scored by shared likes, with small overlaps trusted less
3. This is combined with genre cosine similarity

## 📊 Evaluation
Hit rate@10: starting from one film a user liked, does the top 10 include a film they liked later?
Each user's earliest 80% of ratings is used for training (4,523 test queries).

| Method | Hit rate@10 |
|---|---|
| Original version (0.7 correlation + 0.3 genre) | 27.1% |
| Most popular films (baseline) | 41.7% |
| Similar style | 36.3% |
| Fans also liked | 46.5% |

Similar style scores below the popularity baseline: it trades hit rate for more related suggestions.
The split is per user, not by a single date, and the test set was checked more than once during development, so treat results as indicative.

## 🚀 Run Locally
```bash
pip install -r requirements.txt
streamlit run movie.py
```
Reproduce the results with `python evaluate.py`.

## 📚 Data
[MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) by GroupLens. See their usage terms.

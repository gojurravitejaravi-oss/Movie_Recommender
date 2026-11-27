import streamlit as st
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# ---------- Page Setup ----------
st.set_page_config(page_title="Movie Recommender", page_icon="🎬")
st.title("🎬 Movie Recommender ")



@st.cache_data
def load_data():
    ratings = pd.read_csv("C:/Users/raviteja/Downloads/archive (1)/ml-100k/u.data", sep="\t", names=["user_id","movie_id","rating","timestamp"])
    movies = pd.read_csv("C:/Users/raviteja/Downloads/archive (1)/ml-100k/u.item", sep="|", encoding="latin-1", usecols=[0,1], names=["movie_id","title"])
    df = pd.merge(ratings, movies, on="movie_id")


    pivot = df.pivot_table(index="user_id", columns="title", values="rating")
    movie_corr = pivot.corr(min_periods=50)


    cols = ["movie_id","title","release_date","video_release","imdb_url"] + [f"g{i}" for i in range(19)]
    movies_full = pd.read_csv("C:/Users/raviteja/Downloads/archive (1)/ml-100k/u.item", sep="|", encoding="latin-1", names=cols)
    genre_matrix = movies_full[[f"g{i}" for i in range(19)]]
    content_sim = cosine_similarity(genre_matrix)
    title_to_idx = {title:i for i, title in enumerate(movies_full["title"])}

    return df, movies, movie_corr, movies_full, content_sim, title_to_idx

df, movies, movie_corr, movies_full, content_sim, title_to_idx = load_data()


def hybrid_recommend(movie_name, n=10):
    if movie_name in movie_corr.columns:
        collab = movie_corr[movie_name].fillna(0)
    else:
        collab = pd.Series(0, index=movies_full["title"])

    idx = title_to_idx[movie_name]
    content_scores = pd.Series(content_sim[idx], index=movies_full["title"])

    hybrid = 0.7 * collab + 0.3 * content_scores
    hybrid = hybrid.drop(movie_name, errors="ignore")
    return hybrid.sort_values(ascending=False).head(n)


movie_list = sorted(movies["title"].tolist())
selected_movie = st.selectbox("Select a Movie You Liked", movie_list, index=movie_list.index("Titanic (1997)"))
num = st.slider("How many recommendations?", 5, 15, 10)

if st.button("Recommend Movies"):
    results = hybrid_recommend(selected_movie, n=num)
    st.subheader(f"Because you liked: {selected_movie}")
    for i, (title, score) in enumerate(results.items(), 1):
        st.write(f"**{i}. {title}** - Score: `{round(score, 3)}`")
        st.progress(min(float(score), 1.0))

st.markdown("---")
st.caption("Movie Recommender")

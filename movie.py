import streamlit as st

from recommender import build_model, load_data, recommend

st.set_page_config(page_title="Movie Recommender", page_icon="🎬")
st.title("🎬 Movie Recommender")
st.write("Pick a movie you liked. Recommendations combine what other fans liked with genre similarity.")


MODES = {
    "Similar style": {"genre_weight": 0.3, "popularity_power": 0.5},
    "Fans also liked": {},
}


@st.cache_resource
def load_all(mode):
    ratings, movies = load_data()
    return movies, build_model(ratings, movies, **MODES[mode])


mode = st.radio("Recommendation style", list(MODES), horizontal=True)
movies, model = load_all(mode)
titles = movies["title"].sort_values()

movie_id = st.selectbox(
    "Select a movie you liked",
    titles.index,
    index=list(titles).index("Titanic (1997)"),
    format_func=lambda i: titles[i],
)
count = st.slider("How many recommendations?", 5, 15, 10)

if st.button("Recommend Movies"):
    likes = int(model["likes"][movies.index.get_loc(movie_id)])
    st.subheader(f"Because you liked: {titles[movie_id]}")
    if likes < 20:
        st.warning(f"Only {likes} users liked this film, so these suggestions are less reliable.")
    st.dataframe(recommend(model, movies, movie_id, count), width="stretch")
    st.caption("'Liked both' = users who rated both films 4 or 5. 'Score' ranks results; it is not a probability.")

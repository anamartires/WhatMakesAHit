from pathlib import Path

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Data Exploration",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded")

PROJECT_DIR = Path(__file__).resolve().parents[2]

AUDIO_FEATURES = ["danceability", "energy", "loudness", "speechiness", "acousticness",
                  "instrumentalness", "liveness", "valence", "tempo", "duration_ms"]


@st.cache_data
def load_data():
    return pd.read_csv(PROJECT_DIR / "dataset" / "tracks_clusters.csv")


df = load_data()

# The title and text
st.title("Data Exploration 📊")
st.write("In this tab we can see the most relevant information that we can extract from the data through visual analytics.")
st.sidebar.write("📊 Explore how popularity changes with the genre and with the audio features.")

# Basic info
st.subheader("How does the data look like?")
st.write(f"After cleaning we have **{len(df):,} songs** from **{df['track_genre'].nunique()} genres**.")
st.dataframe(df[["track_name", "artists", "track_genre", "popularity", "hit"] + AUDIO_FEATURES].head(5))

# Target

st.subheader("Distribution of the target:")
fig, ax = plt.subplots(figsize=(8, 3))
sns.histplot(df["popularity"], bins=50, color="#1DB954", ax=ax)
ax.axvline(50, color="black", linestyle="--", label="Hit threshold (50)")
ax.set_title("Popularity of the songs")
ax.legend()
st.pyplot(fig)
st.write(f"Only **{df['hit'].mean():.0%} of the songs are hits** (popularity ≥ 50): the classes are imbalanced.")


# Popularity by genre

st.subheader("Popularity by genre:")
which = st.radio("Show the genres with the...", ("Highest average popularity", "Lowest average popularity"))
n_genres = st.slider("Number of genres", 5, 30, 15)

genre_pop = df.groupby("track_genre")["popularity"].mean().sort_values(ascending=False)
genre_pop = genre_pop.head(n_genres) if which.startswith("Highest") else genre_pop.tail(n_genres)

fig, ax = plt.subplots(figsize=(8, n_genres * 0.3 + 1))
sns.barplot(x=genre_pop.values, y=genre_pop.index, color="#1DB954", ax=ax)
ax.set_xlabel("Average popularity")
ax.set_ylabel("")
st.pyplot(fig)
st.write("The average popularity changes a lot between genres: **the genre is one of the strongest signals of popularity**.")


# Correlations

st.subheader("Correlations")
if st.checkbox("Show the correlation matrix"):
    corr = df[AUDIO_FEATURES + ["popularity"]].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
    st.pyplot(fig)
    st.write("All audio features have a very weak correlation with popularity (|r| < 0.1): "
             "**no single sound feature explains popularity on its own**.")

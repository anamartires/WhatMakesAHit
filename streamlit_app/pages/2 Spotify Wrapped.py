from pathlib import Path

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Spotify Wrapped",
    page_icon="🎁",
    layout="wide",
    initial_sidebar_state="expanded"
)

PROJECT_DIR = Path(__file__).resolve().parents[2]  # WhatMakesAHit folder

# Features that go from 0 to 1 (easy to compare in one chart)
PROFILE_FEATURES = [
    "danceability", "energy", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence"
]

CLUSTER_NAMES = {
    0: "The Hopeless Romantic", # High acousticness, moderate energy, and emotional melodies
    1: "The Party Animal", #High danceability and upbeat rhythms built for the dancefloor
    2: "The Spoken Word Listener", #Very high speechiness and theatrical/dialogue-driven tracks
    3: "The Chaos Coordinator", #Maximum energy, loudness, and fast tempos with near-zero acousticness
    4: "The Deep Thinker", #Peak acousticness and instrumentalness with very low energy
}


@st.cache_data
def load_data():
    df = pd.read_csv(PROJECT_DIR / "dataset" / "tracks_clusters.csv")
    if "hit" not in df.columns:
        df["hit"] = (df["popularity"] >= 50).astype(int)
    if "main_artist" not in df.columns and "artists" in df.columns:
        df["main_artist"] = df["artists"].astype(str).str.split(";").str[0]
    if "sound_profile" not in df.columns and "cluster" in df.columns:
        df["sound_profile"] = df["cluster"].map(CLUSTER_NAMES)
    return df


df = load_data()

st.title("Spotify Wrapped 🎁")
st.write("Our own *Spotify Wrapped* of the dataset: the top artists and genres, what each genre sounds like, "
         "and the sound profiles we found with clustering.")
st.info("Note: the dataset has the same number of songs for every genre, so **'top' means highest average "
        "popularity**, not most listened.")
st.sidebar.write("🎁 Top artists and genres, the sound of each genre, sound profiles and a card for any song.")

# Top artists
st.subheader("🎤 Top artists")
min_songs = st.slider("Minimum number of songs per artist", 5, 30, 10)
top_n = st.slider("Number of artists to show", 5, 20, 10)

artists = (df.groupby("main_artist")
             .agg(songs=("popularity", "size"), avg_popularity=("popularity", "mean"),
                  hits=("hit", "sum"))
             .query("songs >= @min_songs")
             .sort_values("avg_popularity", ascending=False)
             .head(top_n))

fig, ax = plt.subplots(figsize=(8, top_n * 0.35 + 1))
sns.barplot(x=artists["avg_popularity"], y=artists.index, color="#1DB954", ax=ax)
ax.bar_label(ax.containers[0], fmt="%.1f", fontsize=8)
ax.set_xlabel("Average popularity")
ax.set_ylabel("")
st.pyplot(fig)
st.dataframe(artists.round(1))

# Top genres
st.subheader("🎶 Top genres")
top_genres_n = st.slider("Number of genres to show", 5, 20, 10)
genres = (df.groupby("track_genre")
            .agg(avg_popularity=("popularity", "mean"), hit_rate=("hit", "mean"))
            .sort_values("avg_popularity", ascending=False)
            .head(top_genres_n))

fig, ax = plt.subplots(figsize=(8, top_genres_n * 0.35 + 1))
sns.barplot(x=genres["hit_rate"] * 100, y=genres.index, color="#1DB954", ax=ax)
ax.bar_label(ax.containers[0], fmt="%.0f%%", fontsize=8)
ax.set_xlabel("Share of hits (%)")
ax.set_ylabel("")
st.pyplot(fig)

# Sound of a genre
st.subheader("🔊 What does a genre sound like?")
genre_list = sorted(df["track_genre"].unique())
genre = st.selectbox("Choose a genre", genre_list,
                     index=genre_list.index("pop") if "pop" in genre_list else 0)

profile = pd.DataFrame({
    genre: df.loc[df["track_genre"] == genre, PROFILE_FEATURES].mean(),
    "All songs": df[PROFILE_FEATURES].mean(),
})
fig, ax = plt.subplots(figsize=(8, 4))
profile.plot(kind="barh", color=["#1DB954", "grey"], ax=ax)
ax.set_xlim(0, 1)
ax.set_title(f"Average sound of {genre} vs. all songs")
st.pyplot(fig)

# Sound profiles (clusters, Part 7 of the notebook)
st.subheader("🎧 Our 5 sound profiles")
if "sound_profile" not in df.columns:
    st.warning("The file tracks_clusters.csv has no 'sound_profile' column. Run Part 7 of the notebook and save the file again.")
else:
    st.write("With K-means clustering on the audio features we grouped the songs into sound profiles. "
             "Which profile has more hits?")
    summary = (df.groupby("sound_profile")
                 .agg(songs=("hit", "size"), hit_rate=("hit", "mean"),
                      avg_popularity=("popularity", "mean"))
                 .sort_values("hit_rate", ascending=False))

    fig, ax = plt.subplots(figsize=(8, 3.5))
    sns.barplot(x=summary["hit_rate"] * 100, y=summary.index, color="#1DB954", ax=ax)
    ax.bar_label(ax.containers[0], fmt="%.0f%%", fontsize=8)
    ax.set_xlabel("Share of hits (%)")
    ax.set_ylabel("")
    st.pyplot(fig)

    sample = df.sample(min(3000, len(df)), random_state=42)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(data=sample, x="acousticness", y="energy", hue="sound_profile",
                    palette="tab10", s=10, alpha=0.6, ax=ax)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    ax.set_title("Sound profiles: energy vs. acousticness (3,000 songs)")
    st.pyplot(fig)

    st.subheader("🔍 Explore a sound profile")
    selected_profile = st.selectbox(
        "Choose a sound profile",
        summary.index.tolist()
    )

    profile_df = df[df["sound_profile"] == selected_profile]
    col1, col2 = st.columns(2)

    with col1:
        top_songs = (
            profile_df.sort_values("popularity", ascending=False)
            .drop_duplicates(subset=["track_name", "main_artist"])
            .head(10)
            .copy()
        )
        top_songs["label"] = top_songs["track_name"] + " – " + top_songs["main_artist"]

        fig, ax = plt.subplots(figsize=(6, 4.5))
        sns.barplot(x=top_songs["popularity"], y=top_songs["label"], color="#1DB954", ax=ax)
        ax.bar_label(ax.containers[0], fmt="%.0f", fontsize=8, padding=3)
        ax.set_xlim(0, 105)
        ax.set_xlabel("Popularity")
        ax.set_ylabel("")
        ax.set_title(f"Top 10 songs in {selected_profile}")
        st.pyplot(fig)

    with col2:
        top_artists = (
            profile_df.groupby("main_artist")
            .agg(songs=("popularity", "size"), avg_popularity=("popularity", "mean"))
            .query("songs >= 3")
            .sort_values("avg_popularity", ascending=False)
            .head(10)
        )

        fig, ax = plt.subplots(figsize=(6, 4.5))
        sns.barplot(x=top_artists["avg_popularity"], y=top_artists.index, color="#1DB954", ax=ax)
        ax.bar_label(ax.containers[0], fmt="%.1f", fontsize=8, padding=3)
        ax.set_xlim(0, 105)
        ax.set_xlabel("Average popularity (min. 3 songs)")
        ax.set_ylabel("")
        ax.set_title(f"Top 10 artists in {selected_profile}")
        st.pyplot(fig)

# Song card
st.subheader("💿 Your song card")
search = st.text_input("Search a song by its name", value="Blinding Lights")
matches = (df[df["track_name"].str.contains(search, case=False, na=False, regex=False)]
             .sort_values("popularity", ascending=False).head(50))   # most popular first

if search and len(matches) == 0:
    st.write("No songs found. Try another name.")
elif search:
    labels = matches["track_name"] + " – " + matches["artists"] + " (" + matches["track_genre"] + ")"
    choice = st.selectbox("Choose the song", labels.index, format_func=lambda i: labels[i])
    song = df.loc[choice]

    st.write(f"### {song['track_name']}")
    st.write(f"**Artist:** {song['artists']}  |  **Genre:** {song['track_genre']}  |  "
             f"**Popularity:** {song['popularity']}  |  **{'Hit ✅' if song['hit'] == 1 else 'Non-hit ❌'}**")
    if "sound_profile" in df.columns:
        st.write(f"**Sound profile:** {song['sound_profile']}")

    # Compare the song with the typical hit of its genre
    genre_hits = df[(df["track_genre"] == song["track_genre"]) & (df["hit"] == 1)]
    reference = genre_hits if len(genre_hits) > 0 else df[df["hit"] == 1]
    card = pd.DataFrame({
        "This song": song[PROFILE_FEATURES].astype(float),
        f"Typical hit in {song['track_genre']}": reference[PROFILE_FEATURES].mean(),
    })
    fig, ax = plt.subplots(figsize=(8, 4))
    card.plot(kind="barh", color=["#1DB954", "grey"], ax=ax)
    ax.set_xlim(0, 1)
    ax.set_title("Your song vs. the typical hit of its genre")
    st.pyplot(fig)
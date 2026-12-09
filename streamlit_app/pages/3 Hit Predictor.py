import pickle
from pathlib import Path

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Hit Predictor",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded")

PROJECT_DIR = Path(__file__).resolve().parents[2]  # WhatMakesAHit folder

# Same features (and order) as in the notebook
AUDIO_FEATURES = ["danceability", "energy", "loudness", "speechiness", "acousticness",
                  "instrumentalness", "liveness", "valence", "tempo", "duration_min",
                  "key", "mode", "time_signature"]
FEATURES = AUDIO_FEATURES + ["genre_code"]

KEYS = ["C", "C♯/D♭", "D", "D♯/E♭", "E", "F", "F♯/G♭", "G", "G♯/A♭", "A", "A♯/B♭", "B"]


# Load the pickle file with the model and the label encoder (as in Lab 11)
@st.cache_resource
def load_model():
    with open(PROJECT_DIR / "model.pkl", "rb") as file:
        data = pickle.load(file)
    return data


@st.cache_data
def load_data():
    df = pd.read_csv(PROJECT_DIR / "dataset" / "tracks_clusters.csv")
    if "duration_min" not in df.columns and "duration_ms" in df.columns:
        df["duration_min"] = df["duration_ms"] / 60000
    if "hit" not in df.columns:
        df["hit"] = (df["popularity"] >= 50).astype(int)
    return df

data = load_model()
model = data["model"]
le_genre = data["le_genre"]
df = load_data()

st.title("🔮 Hit Predictor 🔮")
st.write("### Pick a song or create your own and find out if it has what it takes to be a hit!")
st.sidebar.write("🔮 Change the features of a song and see how its chance of being a hit changes.")

# 1. Starting point: an existing song or the "average" song
option = st.radio("How do you want to start?", ("Pick an existing song", "Create my own song"))

if option == "Pick an existing song":
    search = st.text_input("Search a song by its name", value="Shape of You")
    matches = (df[df["track_name"].str.contains(search, case=False, na=False, regex=False)]
             .sort_values("popularity", ascending=False).head(50))   # most popular first
    if len(matches) == 0:
        st.warning("No songs found. Try another name.")
        st.stop()
    labels = matches["track_name"] + " – " + matches["artists"] + " (" + matches["track_genre"] + ")"
    choice = st.selectbox("Choose the song", labels.index, format_func=lambda i: labels[i])
    start = df.loc[choice]
    st.write(f"Real popularity: **{start['popularity']}** → **{'Hit ✅' if start['hit'] == 1 else 'Non-hit ❌'}**. "
             "You can change its features below to see what would change the prediction.")
else:
    start = df[AUDIO_FEATURES].median()
    start["track_genre"] = "pop"

# 2. The features (sliders and selectboxes, Lab 4)
st.write("#### Song features")
col1, col2 = st.columns(2)

with col1:
    danceability = st.slider("Danceability", 0.0, 1.0, float(start["danceability"]))
    energy = st.slider("Energy", 0.0, 1.0, float(start["energy"]))
    loudness = st.slider("Loudness (dB)", -47.0, 5.0, float(start["loudness"]))
    speechiness = st.slider("Speechiness", 0.0, 0.66, float(start["speechiness"]))
    acousticness = st.slider("Acousticness", 0.0, 1.0, float(start["acousticness"]))
    instrumentalness = st.slider("Instrumentalness", 0.0, 1.0, float(start["instrumentalness"]))
    liveness = st.slider("Liveness", 0.0, 1.0, float(start["liveness"]))

with col2:
    valence = st.slider("Valence (happiness)", 0.0, 1.0, float(start["valence"]))
    tempo = st.slider("Tempo (BPM)", 30.0, 245.0, float(start["tempo"]))
    duration_min = st.slider("Duration (minutes)", 0.5, 10.0, float(start["duration_min"]))
    key = st.selectbox("Key", range(12), index=int(start["key"]), format_func=lambda k: KEYS[k])
    mode = st.radio("Mode", (1, 0), index=0 if int(start["mode"]) == 1 else 1,
                    format_func=lambda m: "Major" if m == 1 else "Minor", horizontal=True)
    time_signature = st.selectbox("Time signature (beats per bar)", [1, 3, 4, 5],
                                  index=[1, 3, 4, 5].index(int(start["time_signature"])))
    genres = list(le_genre.classes_)
    genre = st.selectbox("Genre", genres, index=genres.index(start["track_genre"]))

# 3. Prediction + explanation
ok = st.button("Predict 🎵")
if ok:
    X_sample = pd.DataFrame([[danceability, energy, loudness, speechiness, acousticness,
                              instrumentalness, liveness, valence, tempo, duration_min,
                              key, mode, time_signature,
                              le_genre.transform([genre])[0]]], columns=FEATURES)

    proba = model.predict_proba(X_sample)[0, 1]
    if proba >= 0.5:
        st.success(f"## It's a hit! 🎉  Probability: {proba:.0%}")
    else:
        st.error(f"## Not a hit (yet) 😕  Probability: {proba:.0%}")

    # Local explanation with SHAP (Lab 11 / SHAP examples)
    st.write("#### Why? 💡")
    st.write("Red bars push the prediction towards **hit**, blue bars towards **non-hit**. "
             "Values are in log-odds; `genre_code` is the genre you chose.")
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        shap_values = explainer(X_sample)
        if len(shap_values.shape) == 3:          # some SHAP versions return one column per class
            shap_values = shap_values[:, :, 1]
        shap.plots.waterfall(shap_values[0], max_display=10, show=False)
        st.pyplot(plt.gcf())
        plt.close()
    except ImportError:
        st.write("Install SHAP to see the explanation: `pip install shap`")

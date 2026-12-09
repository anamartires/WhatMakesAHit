import pickle
from pathlib import Path

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Explainability",
    page_icon="💡",
    layout="wide",
    initial_sidebar_state="expanded")

PROJECT_DIR = Path(__file__).resolve().parents[2]  # WhatMakesAHit folder

AUDIO_FEATURES = ["danceability", "energy", "loudness", "speechiness", "acousticness",
                  "instrumentalness", "liveness", "valence", "tempo", "duration_min",
                  "key", "mode", "time_signature"]
FEATURES = AUDIO_FEATURES + ["genre_code"]

st.title("Model Explainability 💡")
st.write("Our final model is a **LightGBM classifier** (ROC-AUC = 0.88 on the test set). "
         "In this tab we use **SHAP** to understand which features the model uses overall (global explainability). "
         "To see the explanation of a single song (local explainability), go to the **Hit Predictor** tab.")
st.sidebar.write("💡 Which features matter most for the model, and how does each one change the prediction?")

try:
    import shap
except ImportError:
    st.error("This tab needs the SHAP library: `pip install shap`")
    st.stop()


@st.cache_resource
def load_model():
    with open(PROJECT_DIR / "model.pkl", "rb") as file:
        data = pickle.load(file)
    return data


@st.cache_data
def load_sample(n=1000):
    df = pd.read_csv(PROJECT_DIR / "dataset" / "tracks_clusters.csv")
    if "duration_min" not in df.columns and "duration_ms" in df.columns:
        df["duration_min"] = df["duration_ms"] / 60000
    return df.sample(n, random_state=42)


@st.cache_resource
def compute_shap(n=1000):
    data = load_model()
    sample = load_sample(n)
    X = sample[AUDIO_FEATURES].copy()
    X["genre_code"] = data["le_genre"].transform(sample["track_genre"])
    explainer = shap.TreeExplainer(data["model"])
    shap_values = explainer(X[FEATURES])
    if len(shap_values.shape) == 3:          # some SHAP versions return one column per class
        shap_values = shap_values[:, :, 1]
    return shap_values


with st.spinner("Computing SHAP values for 1,000 songs..."):
    shap_values = compute_shap()

# Global importance
st.subheader("Which features matter most?")
plot_type = st.radio("Type of plot", ("Bar plot (average importance)", "Beeswarm (importance + direction)"),
                     horizontal=True)

if plot_type.startswith("Bar"):
    shap.plots.bar(shap_values, max_display=14, show=False)
    st.pyplot(plt.gcf())
    plt.close()
    st.write("Each bar is the average impact of a feature on the prediction. `genre_code` is the genre.")
else:
    shap.plots.beeswarm(shap_values, max_display=14, show=False)
    st.pyplot(plt.gcf())
    plt.close()
    st.write("Each dot is a song. Red = high value of the feature, blue = low value. "
             "Dots on the right push the prediction towards **hit**, dots on the left towards **non-hit**.")

# Effect of one feature
st.subheader("How does each feature change the prediction?")
feature = st.selectbox("Choose a feature", AUDIO_FEATURES, index=AUDIO_FEATURES.index("instrumentalness"))

fig, ax = plt.subplots(figsize=(8, 4))
shap.plots.scatter(shap_values[:, feature], ax=ax, show=False)
st.pyplot(fig)
plt.close()
st.write(f"Each dot is a song: its value of **{feature}** (x axis) and how much that value pushes the prediction "
         "up (above 0, towards hit) or down (below 0, towards non-hit).")
import streamlit as st

st.set_page_config(
    page_title="Welcome",
    page_icon="👋",
    layout="wide",
    initial_sidebar_state="expanded")

st.sidebar.header("Navigate through the different tabs to explore the app")
st.sidebar.write("📢 In the welcome tab you will find a brief introduction to the project: what does a song need to be a hit?")

# The title
st.title("What does a song need to be a hit? 🎧")

# Introduction
st.subheader("Introduction to the use case:")
st.write("We are the data team of a record label. Every week we receive new songs and we have to decide "
         "which ones to invest in. In this app we analyse more than 75,000 Spotify songs to understand "
         "which factors drive a song's popularity, we predict whether a song will be a **hit** "
         "(popularity ≥ 50) and we explain **why** the model makes each prediction.")

# Questions
st.subheader("Our questions:")
st.write("1. Which audio features are linked to popularity, and does this change by genre?")
st.write("2. How much of popularity is explained by the sound itself vs. its genre?")
st.write("3. For a given song, what explains its predicted chance of being a hit, and what would change it?")

# Data
st.subheader("The data:")
st.write("We use the **Spotify Tracks Dataset** (Kaggle): 114,000 tracks from 114 genres with their popularity "
         "(0–100) and their audio features (danceability, energy, loudness, acousticness...). "
         "After cleaning (duplicates, popularity = 0, outliers) we keep **75,093 songs**, of which **27% are hits**.")

# Tabs
st.subheader("What you will find in each tab:")
st.write("📊 **Data Exploration** – how popularity relates to genre and to the audio features.")
st.write("🎁 **Spotify Wrapped** – top artists and genres, the sound of each genre and our 5 sound profiles.")
st.write("🔮 **Hit Predictor** – pick a song or create your own and get its probability of being a hit, with an explanation.")
st.write("💡 **Model Explainability** – which features matter most for the model overall (SHAP).")

st.write("---")
st.write("Visual Analytics – Final project (UPF 2026-2027) · Irune López González & Ana Clara Ferraz Martires")

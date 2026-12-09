# Song Popularity: What Does a Song Need to Be a Hit?

Visual analytics project exploring which factors drive a song's popularity on Spotify. We train a machine learning model to predict whether a song will be a hit and use explainable AI (SHAP) to understand its predictions. The results are presented in an interactive Streamlit app.

Final project for the Visual Analytics course at Universitat Pompeu Fabra (UPF), 2026–2027.

## Questions

- Which audio features are linked to popularity, and does this change by genre?
- For a given song, what explains its predicted chance of being a hit?

## Dataset

[Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) (Kaggle): 114,000 tracks across 114 genres, with popularity scores and audio features.

## Project components

- Exploratory data analysis
- Hit / non-hit classification model
- Explainability with SHAP
- Streamlit web app

## Project Structure

```text
WhatMakesAHit/
├── dataset/
│   ├── dataset.csv              # Raw Kaggle dataset
│   └── tracks_clusters.csv      # Cleaned dataset with hit labels and sound profiles
├── streamlit_app/
│   ├── Welcome.py               # Main Streamlit entry point
│   ├── requirements.txt         # Python dependencies
│   └── pages/
│       ├── 1 Data Exploration.py
│       ├── 2 Spotify Wrapped.py
│       ├── 3 Hit Predictor.py
│       └── 4 Model Explainability.py
├── ExploratoryDataAnalysis.ipynb # Data cleaning, clustering, modeling & SHAP notebook
├── model.pkl                     # Trained LightGBM classifier & genre encoder
└── README.md
```
## How to run

### For windows

```bash
cd WhatMakesAHit
pip install -r streamlit_app/requirements.txt (pip3 install -r streamlit_app/requirements.txt for MacOS users)
streamlit run app/Welcome.py (python3 -m streamlit run Welcome.py for MacOS users)
```
### For macOS users:

```bash
cd WhatMakesAHit
pip3 install -r streamlit_app/requirements.txt for MacOS users
python3 -m streamlit run Welcome.py for MacOS users
```

## Authors

- Irune López González
- Ana Clara Ferraz Martires

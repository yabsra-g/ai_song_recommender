import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

df = pd.read_csv("music.csv")

audio_features = [
    'Danceability', 'Energy', 'Key', 'Loudness', 'Mode', 'Speechiness',
    'Acousticness', 'Instrumentalness', 'Liveness', 'Valence', 'Tempo', 'Duration_ms'
]

scaler = MinMaxScaler()
scaled_features = scaler.fit_transform(df[audio_features])

similarity_matrix = cosine_similarity(scaled_features)

indices = pd.Series(df.index, index=df['SongName'].str.lower()).drop_duplicates()

def recommend(song_name, top_n=5):
    song_name = song_name.lower()

    if song_name not in indices:
        return f"Song '{song_name}' not found in the dataset."

    idx = indices[song_name]

    if similarity_matrix.shape[0] != len(df):
        raise ValueError("Similarity matrix and dataframe are misaligned. Recompute similarity_matrix.")

    sim_scores = similarity_matrix[idx].flatten()

    sim_scores = [(i, float(sim)) for i, sim in enumerate(sim_scores) if i < len(df)]

    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    top_indices = [i for i, _ in sim_scores[1:top_n+1] if i < len(df)]

    recommendations = df.iloc[top_indices][['SongName', 'ArtistName', 'Popularity']].reset_index(drop=True)

    return recommendations

st.title("AI Music Recommender")
st.markdown("Find songs that sound similar based on **audio features** (danceability, tempo, energy, etc.).")

song_input = st.text_input("Enter a song title:", "")

if song_input:
    results = recommend(song_input, top_n=4)
    if 'Message' in results.columns:
        st.warning(results['Message'][0])
    else:
        st.subheader(f"🎧 Songs similar to '{song_input}':")
        st.dataframe(results)
        

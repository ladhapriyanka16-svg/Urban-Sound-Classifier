import streamlit as st
import numpy as np
import librosa
from tensorflow.keras.models import load_model   # or joblib

# Load model
model = load_model("model.h5")

# Your class labels
classes = ["dog", "children", "other"]

st.set_page_config(page_title="Urban Sound Classifier", layout="centered")

st.title("🎧 Urban Sound Classifier")

uploaded_file = st.file_uploader("Upload a WAV file", type=["wav"])

if uploaded_file is not None:
    st.audio(uploaded_file)

    # Save temp file
    with open("temp.wav", "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Extract features
    audio, sample_rate = librosa.load("temp.wav")
    mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
    mfccs_scaled = np.mean(mfccs.T, axis=0)
    mfccs_scaled = mfccs_scaled.reshape(1, -1)

    # Predict
    prediction = model.predict(mfccs_scaled)
    predicted_index = np.argmax(prediction)

    st.subheader("🔍 Prediction Result")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Class", classes[predicted_index])

    with col2:
        st.metric("Confidence", f"{float(np.max(prediction)):.4f}")

# Dark theme
st.markdown("""
<style>
.stApp {
    background-color: #0e1117;
    color: white;
}
</style>
""", unsafe_allow_html=True)
        